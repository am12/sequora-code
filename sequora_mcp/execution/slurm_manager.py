"""
SLURM job manager for submitting and monitoring bioinformatics tools.

Handles:
- Job script generation
- Job submission via sbatch
- Status polling
- Result retrieval
- Error handling and logging
"""

import asyncio
import subprocess
import uuid
import time
import re
import json
from pathlib import Path
from typing import Dict, Optional, List
import logging

from sequora_mcp.paths import JOBS_DIR, TORCH_HOME, slurm_env_setup, slurm_partition
from sequora_mcp.tools.base import ToolResult

logger = logging.getLogger(__name__)


class SlurmJobManager:
    """
    Manager for SLURM job submission and monitoring.

    Features:
    - Submit jobs with custom resource requirements
    - Poll job status asynchronously
    - Retrieve results from job output files
    - Handle timeouts and failures
    - Clean up job files
    """

    def __init__(self, work_dir: Optional[str] = None):
        """
        Args:
            work_dir: Directory for SLURM job scripts and outputs
        """
        self.work_dir = Path(work_dir) if work_dir else JOBS_DIR
        self.work_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"SlurmJobManager initialized with work_dir: {self.work_dir}")

    def _build_slurm_script(
        self,
        job_name: str,
        command: str,
        config: Dict,
        output_file: Path,
        error_file: Path
    ) -> str:
        """
        Build SLURM job script.

        Args:
            job_name: Job name for SLURM
            command: Shell command to execute
            config: SLURM configuration (partition, cpus, mem, time, gres)
            output_file: Path to stdout output
            error_file: Path to stderr output

        Returns:
            Complete SLURM batch script as string
        """
        partition = config.get('partition') or slurm_partition()
        partition_line = f"#SBATCH --partition={partition}\n" if partition else ""
        script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
{partition_line}#SBATCH --cpus-per-task={config.get('cpus_per_task', 4)}
#SBATCH --mem={config.get('mem', '16G')}
#SBATCH --time={config.get('time', '01:00:00')}
#SBATCH --output={output_file}
#SBATCH --error={error_file}
"""
        # Add GPU if requested
        if 'gres' in config:
            script += f"#SBATCH --gres={config['gres']}\n"

        # Add modules and environment
        script += f"""
# This process's environment (site setting slurm_env_setup, sequora_mcp/paths.py)
{slurm_env_setup()}

# Redirect model-weight/package caches off $HOME (15GB quota, and the only
# writable location a bare `conda activate` guarantees) onto $SCRATCH.
# torch.hub (used e.g. by esm.pretrained.esmfold_v1(), which downloads a
# multi-GB checkpoint via torch.hub.load_state_dict_from_url) resolves its
# cache dir from $TORCH_HOME first, before falling back to
# $XDG_CACHE_HOME/torch/hub or ~/.cache/torch/hub -- see
# https://docs.pytorch.org/docs/stable/hub.html#torch.hub.get_dir. Exported
# here (not just in an interactive test shell) so this redirect applies no
# matter which node/session submits the job.
export TORCH_HOME="{TORCH_HOME}"
mkdir -p "$TORCH_HOME"

# This cluster's default shell environment carries a stale CUDA_HOME
# (/share/software/user/open/cuda/9.0.176, a 2017-era CUDA 9 install) that is
# not exported by this project's ~/.bashrc but leaks in from whatever session
# submits the job. It is irrelevant here -- the `sequora` env's PyTorch build is
# CPU-only (torch.version.cuda is None), so no SLURM job in this project can
# actually use CUDA regardless -- but leaving it set risks confusing any
# tool's build-vs-runtime CUDA detection (e.g. openfold's setup.py, a
# dependency of ESMFold, branches on CUDA_HOME to decide whether to compile
# its CUDA extension or a CPU stub). Unset so every job sees a clean, CPU-only
# environment that matches what's actually installed.
unset CUDA_HOME

# Set up environment
set -e  # Exit on error
set -u  # Exit on undefined variable
set -o pipefail  # Exit on pipe failure

echo "Job started at $(date)"
echo "Running on node: $(hostname)"
echo "Working directory: $(pwd)"
echo ""

"""
        # cd into this job's own dedicated directory before running the
        # caller's command. Without this, the job's cwd is whatever directory
        # `sbatch` happened to be invoked from (there is no reason for that to
        # be job_dir -- it commonly isn't), yet every tool that uses
        # SlurmJobManager writes its result via a relative path (e.g.
        # ESMFoldTool.slurm_execute()'s job script does
        # `open("result.json", "w")`), and _read_job_results() only ever looks
        # for result.json inside job_dir. Confirmed as a real bug via a live
        # run (job 40759823, 2026-08-25): the underlying model inference
        # completed with no error, but its result.json landed at the
        # submitting shell's cwd instead of job_dir, so _read_job_results()
        # found no result.json there and silently fell back to its
        # output.log-only success path -- returning success=True with none of
        # the tool's actual structured output (see logs/LOG.md same date).
        script += f'cd "{output_file.parent}"\n'
        script += """echo "Changed to job directory: $(pwd)"
echo ""

# Execute command
"""
        script += f"{command}\n"

        script += """
echo ""
echo "Job completed at $(date)"
"""
        return script

    async def submit_job(
        self,
        tool_name: str,
        command: str,
        config: Dict,
        input_data: Optional[Dict] = None
    ) -> tuple[str, Path]:
        """
        Submit SLURM job.

        Args:
            tool_name: Name of tool for job naming
            command: Shell command to execute
            config: SLURM resource configuration
            input_data: Optional input data to save as JSON

        Returns:
            Tuple of (slurm_job_id, job_dir)
        """
        # Create unique job directory
        job_id = f"{tool_name}_{uuid.uuid4().hex[:8]}"
        job_dir = self.work_dir / job_id
        job_dir.mkdir()

        # Write input data if provided
        if input_data:
            input_file = job_dir / "input.json"
            input_file.write_text(json.dumps(input_data, indent=2))
            logger.debug(f"Wrote input data to {input_file}")

        # Create output/error file paths
        output_file = job_dir / "output.log"
        error_file = job_dir / "error.log"
        result_file = job_dir / "result.json"

        # Build job script
        script_content = self._build_slurm_script(
            job_name=job_id,
            command=command,
            config=config,
            output_file=output_file,
            error_file=error_file
        )

        # Write job script
        script_path = job_dir / "job.sh"
        script_path.write_text(script_content)
        script_path.chmod(0o755)

        logger.info(f"Submitting SLURM job: {job_id}")
        logger.debug(f"Job script: {script_path}")
        logger.debug(f"Command: {command}")

        # Submit job via sbatch
        try:
            result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
                check=True
            )

            # Parse SLURM job ID from sbatch output
            # Example output: "Submitted batch job 12345678"
            match = re.search(r"Submitted batch job (\d+)", result.stdout)
            if not match:
                raise ValueError(f"Failed to parse SLURM job ID from: {result.stdout}")

            slurm_job_id = match.group(1)
            logger.info(f"SLURM job {job_id} submitted with ID: {slurm_job_id}")

            # Save job metadata
            metadata_file = job_dir / "metadata.json"
            metadata_file.write_text(json.dumps({
                "job_id": job_id,
                "slurm_job_id": slurm_job_id,
                "tool_name": tool_name,
                "command": command,
                "config": config,
                "submitted_at": time.time(),
                "status": "SUBMITTED"
            }, indent=2))

            return slurm_job_id, job_dir

        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to submit SLURM job: {e.stderr}")
            raise Exception(f"SLURM submission failed: {e.stderr}")

    def _check_job_status(self, slurm_job_id: str) -> str:
        """
        Check SLURM job status.

        Args:
            slurm_job_id: SLURM job ID

        Returns:
            Job status: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT, UNKNOWN
        """
        try:
            # Use sacct to check job status (more reliable than squeue)
            result = subprocess.run(
                ["sacct", "-j", slurm_job_id, "--format=State", "--noheader"],
                capture_output=True,
                text=True,
                check=True
            )

            # Parse status (first line is usually the main job)
            lines = result.stdout.strip().split('\n')
            if lines:
                status = lines[0].strip()
                logger.debug(f"Job {slurm_job_id} status: {status}")
                return status
            else:
                logger.warning(f"No status found for job {slurm_job_id}")
                return "UNKNOWN"

        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to check job status: {e.stderr}")
            return "UNKNOWN"

    def _read_job_results(self, job_dir: Path) -> ToolResult:
        """
        Read job results from output files.

        Args:
            job_dir: Job directory containing output files

        Returns:
            ToolResult with job output or error
        """
        result_file = job_dir / "result.json"
        output_file = job_dir / "output.log"
        error_file = job_dir / "error.log"

        # Check if result file exists (tool should write this)
        if result_file.exists():
            try:
                result_data = json.loads(result_file.read_text())
                logger.info(f"Read result from {result_file}")
                return ToolResult(
                    success=True,
                    data=result_data,
                    metadata={"job_dir": str(job_dir)}
                )
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse result file: {e}")
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Invalid result file: {e}"
                )

        # Fallback: read output log
        if output_file.exists():
            output_content = output_file.read_text()
            logger.warning(f"No result.json found, using output.log")
            return ToolResult(
                success=True,
                data={"output": output_content},
                metadata={"job_dir": str(job_dir)}
            )

        # No results found
        error_content = error_file.read_text() if error_file.exists() else "No error log"
        logger.error(f"No results found in {job_dir}")
        return ToolResult(
            success=False,
            data=None,
            error=f"Job produced no results. Error log: {error_content[:500]}"
        )

    async def wait_for_completion(
        self,
        slurm_job_id: str,
        job_dir: Path,
        timeout: int = 3600,
        poll_interval: int = 10
    ) -> ToolResult:
        """
        Wait for SLURM job to complete and return results.

        Args:
            slurm_job_id: SLURM job ID
            job_dir: Job directory
            timeout: Maximum wait time in seconds (default: 1 hour)
            poll_interval: Polling interval in seconds (default: 10s)

        Returns:
            ToolResult with job results or error
        """
        start_time = time.time()
        logger.info(f"Waiting for job {slurm_job_id} to complete (timeout: {timeout}s)")

        while time.time() - start_time < timeout:
            status = self._check_job_status(slurm_job_id)

            if status == "COMPLETED":
                logger.info(f"Job {slurm_job_id} completed successfully")
                return self._read_job_results(job_dir)

            elif status in ["FAILED", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY"]:
                logger.error(f"Job {slurm_job_id} failed with status: {status}")
                error_file = job_dir / "error.log"
                error_content = error_file.read_text() if error_file.exists() else "No error log"
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Job failed with status {status}. Error: {error_content[:500]}"
                )

            elif status == "TIMEOUT":
                logger.error(f"Job {slurm_job_id} exceeded SLURM time limit")
                return ToolResult(
                    success=False,
                    data=None,
                    error="Job exceeded SLURM time limit"
                )

            elif status in ["PENDING", "RUNNING"]:
                logger.debug(f"Job {slurm_job_id} status: {status}, waiting...")
                await asyncio.sleep(poll_interval)

            else:
                logger.warning(f"Job {slurm_job_id} has unknown status: {status}")
                await asyncio.sleep(poll_interval)

        # Timeout reached
        logger.error(f"Job {slurm_job_id} exceeded timeout of {timeout}s")
        return ToolResult(
            success=False,
            data=None,
            error=f"Job exceeded timeout of {timeout}s"
        )

    async def submit_and_wait(
        self,
        tool_name: str,
        command: str,
        config: Dict,
        input_data: Optional[Dict] = None,
        timeout: int = 3600
    ) -> ToolResult:
        """
        Submit job and wait for completion (convenience method).

        Args:
            tool_name: Name of tool
            command: Shell command to execute
            config: SLURM resource configuration
            input_data: Optional input data
            timeout: Maximum wait time in seconds

        Returns:
            ToolResult with job results or error
        """
        slurm_job_id, job_dir = await self.submit_job(
            tool_name=tool_name,
            command=command,
            config=config,
            input_data=input_data
        )

        return await self.wait_for_completion(
            slurm_job_id=slurm_job_id,
            job_dir=job_dir,
            timeout=timeout
        )

    def cleanup_job(self, job_dir: Path):
        """
        Clean up job directory (optional).

        Args:
            job_dir: Job directory to remove
        """
        try:
            import shutil
            shutil.rmtree(job_dir)
            logger.info(f"Cleaned up job directory: {job_dir}")
        except Exception as e:
            logger.warning(f"Failed to clean up {job_dir}: {e}")

    def get_job_info(self, job_dir: Path) -> Dict:
        """
        Get job information from metadata file.

        Args:
            job_dir: Job directory

        Returns:
            Job metadata dict
        """
        metadata_file = job_dir / "metadata.json"
        if metadata_file.exists():
            return json.loads(metadata_file.read_text())
        return {}
