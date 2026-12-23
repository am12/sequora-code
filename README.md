# Sequora

**Preprint:** [Sequora: Decoding biological sequences through agentic reasoning](https://www.biorxiv.org/content/10.64898/2026.12.18.774608v1) (bioRxiv, 2026)

Sequora is an AI agent that annotates biological sequences. Given a DNA, RNA or
protein sequence and a question, it decides which bioinformatics tools to run
(homology search, domain and structure analysis, genome annotation, variant effect
prediction, pathway and literature databases), reads their output, and returns
structured claims. Every claim is associated with a claim type (gene identity, domain, pathogenicity, etc.), how confident
the agent is, and which alignments, database records or papers support it, so
you can audit the reasoning trace. 

The base agent here is Claude Sonnet 5.5 running through the Claude Agent SDK. It reaches 75
tools through six [Model Context Protocol](https://modelcontextprotocol.io)
servers, which run locally next to it. Some tools call public web services
(UniProt, InterPro, NCBI, Ensembl, PDB and others), and some run programs such as
MMseqs2, BLAST+ and HMMER against a local copy of the reference databases, which
we call the data lake. *We note that the paper's results were largely run on the Sonnet 4.6 model,
as that was the most recent model at the time of the study.*

<p align="center">
  <img src="docs/overview.png" alt="Sequora's tool servers, claim and evidence structure, optional critic, and case studies" width="820">
</p>

This repository has everything needed to run Sequora: the agent, its tool
servers, software environments, and a downloader that builds the data
lake from the original public sources.

[Setup](#setup) · [Running Sequora](#running-sequora) · [Tools](#tools) · [Good to know](#good-to-know) · [Citation](#citation) · [License](#license)

## Setup

### What you need

| | |
|---|---|
| Operating system | Linux on x86-64. Tested on Ubuntu 24.04 and CentOS 7 (glibc 2.17). macOS on Apple silicon can install the `minimal` and `standard` environments. |
| Disk | 3 GB for the `standard` environment (7 GB for `full`) and 11–13 GB for the complete data lake. The optional large datasets add up to 170 GB. |
| Memory | 8 GB is enough to run analyses. Building the optional UniRef50 index needs about 100 GB of memory. |
| Network | Internet access for the Claude API, for tools that query public databases, and to download the data lake. |
| API key | An [Anthropic API key](https://console.anthropic.com/settings/keys). An analysis with the default model typically costs $0.10–0.25. |

### 1. Install the software

Sequora's environments are managed by [pixi](https://pixi.sh), which installs
the Python packages and the compiled bioinformatics programs (from conda-forge and
bioconda) together, at the exact versions in `pixi.lock`. If you don't have pixi,
install it first:

```bash
curl -fsSL https://pixi.sh/install.sh | sh     # then open a new terminal
```

Then get the code and install an environment:

```bash
git clone https://github.com/am12/sequora-code.git
cd sequora-code
pixi install -e standard
```

Pick the environment based on the tools you need. For most uses, `standard` is sufficient.

| Environment | Size | Adds |
|---|---|---|
| `minimal` | 0.8 GB | The agent and every tool that calls a web service, without compiled programs. This is designed to be lightweight, but may encounter API bottlenecking. |
| `standard` | 3 GB | MMseqs2, BLAST+, HMMER and DIAMOND for homology and domain search, local Foldseek, the AlphaMissense table reader, and plotting. |
| `full` | 7 GB | Gene finding and genome annotation (Prodigal, AUGUSTUS, tRNAscan-SE, barrnap, BUSCO, AGAT, Liftoff, minimap2) and PyTorch for splice site prediction and custom tools. |
| `dev` | 7 GB | `full` plus pytest. |

On older Linux systems with glibc below 2.28 (CentOS or RHEL 7, which many
clusters still run), add `-el7` to the name: `pixi install -e standard-el7`.
Check your version with `ldd --version`.

The following commands run inside the environment. Either open a shell in it with
`pixi shell -e standard`, or put `pixi run -e standard` in front of each command.

### 2. Download the data lake

The data lake is the set of reference databases the local tools search. It is
not stored in this repository. `sequora datalake download` fetches each dataset
from its original source and builds the search indexes on your machine. To see
what is available and what you already have:

```bash
sequora datalake list
```

Download the required tier first (11 GB on disk; about 15 minutes, depending
mostly on how fast EBI's servers are):

```bash
sequora datalake download
```

and, if you have room, the recommended tier as well (1.8 GB additional):

```bash
sequora datalake download recommended
```

| Tier | Dataset | On disk | Used by |
|---|---|---|---|
| required | `swissprot` UniProtKB/Swiss-Prot for MMseqs2 | 3.6 GB | `search_homologs`, `mmseqs_protein` |
| | `pfam` Pfam-A profiles for HMMER | 7.3 GB | `hmmer_domain_search` |
| | `go` Gene Ontology | 30 MB | GO term lookup and propagation |
| | `gene_reference` NCBI Gene, GENCODE, TRRUST and MSigDB tables | 30 MB | `lookup_gene`, `query_trrust`, `gene_set_enrichment` |
| recommended | `blast_swissprot` Swiss-Prot for BLAST | 340 MB | `blast_protein`, `search_homologs` |
| | `silva` SILVA 138.2 small-subunit rRNA | 290 MB | `identify_species` |
| | `alphamissense` AlphaMissense scores ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)) | 1.2 GB | `predict_missense_pathogenicity` |
| optional | `uniref50` UniRef50 for MMseqs2 | 121 GB | `search_homologs` on non-model organisms |
| | `hg38` human genome, per-chromosome minimap2 indexes | 9 GB | `align_to_human_genome`, `align_to_genome` |
| | `model_genomes` yeast, worm, fly, frog, zebrafish, chicken, rat, mouse, cow | 38 GB | `align_to_genome`, `identify_species_local` |
| | `openspliceai_weights` OpenSpliceAI models | 30 MB | `predict_splice_effects` (`full` environment) |

Tiers include the ones above them, so `download recommended` also fetches anything
still missing from `required`. To fetch individual datasets, name them:
`sequora datalake download --only uniref50,hg38`.

Tools whose dataset is missing still work where they can: without Swiss-Prot for
BLAST, `blast_protein` queries NCBI instead; without Pfam, `hmmer_domain_search`
uses EBI's HMMER service. These remote fallbacks are slower, sometimes by minutes
per call.

A few details:

- **Downloads resume.** EBI's servers in particular drop connections and refuse
  them for minutes at a time. The downloader retries and resumes partial files,
  and if a dataset still fails, running the same command again continues where
  it stopped. Datasets that are already built are skipped (`--force` rebuilds
  them).
- **Releases are recorded.** The downloader fetches the current release of each
  source and writes what it got, and when, to `data/.datalake/`.
  `sequora datalake list` shows it. The paper's analyses used UniProt 2026_03
  and an earlier Pfam release, so new downloads will differ slightly.
- **Location.** By default the data lake goes in `data/` and
  `mmseqs_databases/` inside the repository. To keep it on another disk, copy
  `sequora_site.example.toml` to `sequora_site.toml` and set `data_dir` and
  `mmseqs_db_dir`. The downloader and the tools both read these settings. If
  your group already has a copy, point these settings at it instead of
  downloading again.
- **Large datasets on a cluster.** UniRef50 and the genome indexes take hours
  and a lot of memory to build. Run them as a batch job rather than on a login
  node, for example with Slurm:

  ```bash
  sbatch --time=12:00:00 --cpus-per-task=16 --mem=128G \
         --wrap "pixi run -e standard sequora datalake download --only uniref50 --threads 16"
  ```

### 3. Set your API key

Sequora needs an Anthropic API key. Set it in your shell:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

or save it in a private, read-only file, which Sequora loads automatically:

```bash
mkdir -p ~/.keys && chmod 700 ~/.keys
printf '%s\n' "sk-ant-..." > ~/.keys/anthropic.key && chmod 600 ~/.keys/anthropic.key
```

A few tools need settings of their own. Without them, those tools are skipped
or run more slowly:

| Setting | What it enables |
|---|---|
| `EBI_CONTACT_EMAIL` | Your email address. EBI requires one with every job submission, so `trembl_uniref_search`, one tier of `search_homologs`, and the InterProScan fallback of `search_interpro_domains` need it. |
| `NCBI_API_KEY` ([get one](https://account.ncbi.nlm.nih.gov/settings/)) | Raises the NCBI rate limit from 3 to 10 requests a second, for PubMed, PMC and ClinVar. |
| `OMIM_API_KEY` ([request](https://omim.org/api)) | `query_omim_diseases`. |
| `BIOGRID_API_KEY` ([get one](https://webservice.thebiogrid.org/)) | `query_biogrid_interactions`. |
| `PAPERCLIP_API_KEY` | Adds the hosted `paperclip` literature server, which the agent prefers over PubMed for literature evidence: semantic search over full-text papers (PMC, bioRxiv, medRxiv, arXiv) plus FDA, clinical-trial and protein-database sources. Without it the agent uses `search_pubmed`, `search_pmc` and `search_biorxiv` instead. |

These should be exported as environment variables (see Anthropic API key example above). The keys can also go in `~/.keys/ncbi.key`,
`~/.keys/omim.key`, `~/.keys/biogrid.key`, and `~/.keys/paperclip.key`.

### 4. Check the setup

```bash
sequora check
```

This lists every tool that cannot run or is running in a reduced mode, and what
it is missing. With the `standard` environment and the
required and recommended datasets, 51 of the 75 tools should be ready and 7 more run
in a reduced mode; the rest need the `full` environment, an optional dataset or
an API key.

## Running Sequora

### From the command line

```bash
sequora analyze examples/candida_auris_KAK8443184.fasta \
    -q "What is this protein and what does it do?" -o result.json
```

The input is a sequence or a FASTA file with one record. `-q` is the question;
without it Sequora writes a general annotation. A run takes one to a few
minutes. Sequora prints a summary and its claims, and `-o` saves the full result
as JSON:

```text
Summary
  This is a fungal RRP3 protein, an ATP-dependent DEAD-box rRNA helicase and the ortholog of
  human DDX47. Its closest Swiss-Prot match is Debaryomyces hansenii RRP3 [UniProt:Q6BQ61], at
  79% identity over 98% of the query with E=3e-239. The other top hits are all RRP3 proteins
  from yeasts and other fungi, at 57-78% identity. ...

Claims (5)
   1. [0.93] gene_identity: The query is a fungal ortholog of the nucleolar DEAD-box ATP-dependent rRNA helicase RRP3 (DDX47 family). ...
      evidence: MMseqs2 (Swiss-Prot):Q6BQ61, MMseqs2 (Swiss-Prot):A5DQF1
   2. [0.90] homology: The protein is homologous to fungal RRP3 proteins across a wide range of fungi. ...
      evidence: MMseqs2 (Swiss-Prot):Q9P6N8, PubMed:16963496
   3. [0.93] domain: The protein has the two-lobed DEAD-box helicase core. ...
      evidence: HMMER/Pfam:PF00270, HMMER/Pfam:PF00271, InterPro (on closest homolog Q6BQ61):IPR044765
   4. [0.82] function: The protein most likely works as an ATP-dependent RNA helicase in ribosome biogenesis, specifically pre-rRNA processing. ...
      evidence: UniProt/InterPro:Q6BQ61, PubMed:16963496
   5. [0.78] process: The protein is expected to take part in rRNA processing and ribosome biogenesis in the nucleolus. ...
      evidence: PubMed:16963496, MMseqs2 (Swiss-Prot):Q5ACU6

Tools: 7 calls (0 failed)   Cost: $0.18   Time: 1.0 min
Full result: result.json
```

Other options: `-p` chooses a preset (below), `--model` and `--effort` override
the preset's model and reasoning effort, `--max-turns` limits how many steps the
agent takes, and `--json` prints the full result instead of the summary. Run
`sequora analyze --help` for details.

### Presets

A preset fixes the models and how the agent works. `sequora presets` lists them.

| Preset | Models | Notes |
|---|---|---|
| `balanced_sonnet` | Claude Sonnet 5.5 | The default. |
| `fast_haiku` | Claude Haiku 4.5 | Fastest and cheapest, for quick looks. |
| `cost_optimized_ac` | Sonnet 5.5, Haiku 4.5 critic | A second model reviews each claim against the tool evidence and adjusts its confidence. |
| `balanced_ac` | Sonnet 5.5, Sonnet 5.5 critic | A stronger review. |
| `paper_sonnet_4_6` | Claude Sonnet 4.6 | The setup behind the paper's results (contains the custom calibration head). |

### From Python

```python
from sequora import analyze_sequence

result = analyze_sequence(
    "MAIKANPNRKKEKFPSRTKDALALAEKIKENALKQKLL...",
    context="What is this protein and what does it do?",
)

print(result["summary"])
for claim in result["claims"]:
    print(f"{claim['confidence']:.2f}  {claim['claim_type']}: {claim['statement']}")
```

`preset=` takes any preset name, and the result has the same shape whichever you
pick. With an actor-critic preset the claims carry the critic's reviewed
confidence, each alongside its `original_confidence`; the unreviewed analysis
stays in `result["actor"]` and the review itself in `result["critic"]`.

To annotate many sequences, `examples/annotate_fasta.py` runs through a FASTA
file and saves one JSON result per record. It skips records that are already
done, so you can stop and restart it:

```bash
python examples/annotate_fasta.py proteins.fasta results/ --question "What does this protein do?"
```

### Result output format

| Field | Contents |
|---|---|
| `summary` | A short answer in prose, with citations. |
| `claims` | The claims. Each has a `claim_type` (such as `gene_identity`, `homology`, `function`, `domain` or `pathogenicity`), a `statement`, a `confidence` between 0 and 1, and its `evidence`: the source database or paper, the accession or PubMed ID, etc. |
| `tool_calls` | Every tool the agent called and a summary of the output. |
| `confidence_calibration` | Confidence scores, the original scores, and the reason if they were left raw. |
| `total_cost_usd`, `processing_time`, `num_turns` | Run cost and time. |
| `truncated` | `true` if the agent ran out of turns before finishing. |

## Tools

| Server | Tools | Examples |
|---|---|---|
| `sequence-search` | 11 | Tiered homology search (Swiss-Prot, UniRef50, BLAST, TrEMBL, NCBI nr), MMseqs2, BLAST, species identification, genome alignment |
| `protein-analysis` | 23 | UniProt, InterPro, Pfam (HMMER), GO, KEGG, Reactome, OrthoDB, PDB, ESMFold and AlphaFold structures, Foldseek, ESM Atlas, signal peptides, transmembrane helices |
| `genome-annotation` | 15 | Prodigal, AUGUSTUS, TD2, tRNAscan-SE, barrnap, BUSCO, AGAT, Liftoff, RefSeq, Ensembl, ENA, translation |
| `variant-regulation` | 11 | AlphaMissense, Ensembl VEP, dbSNP, ClinVar, GTEx, regulatory elements, JASPAR, TRRUST, RNAcentral, splice-site prediction |
| `pathways-disease` | 5 | STRING, BioGRID, OMIM, Open Targets, gene-set enrichment |
| `literature-utilities` | 10 | PubMed, PMC, bioRxiv, variant literature, plots and reports |

`sequora check --all` lists all 75 and whether each can run on your machine.

`paperclip` is a hosted literature service and joins this set
automatically when `PAPERCLIP_API_KEY` or `~/.keys/paperclip.key` resolves. It is
the agent's first choice for literature evidence; with no key the six local servers
above are the whole set and literature questions go to PubMed, PMC and bioRxiv.
Only its read-only tools are offered — the ones that would modify a paperclip
account are blocked — and a run under a knowledge cutoff blocks the server outright.

Three tools require software to be separately downloaded. Without it,
the tool will report that it is unavailable and the agent works with the others:

- `openfold_structure` runs AlphaFold2 locally through
  [OpenFold](https://github.com/aqlaboratory/openfold), which has to be built
  for your GPU, plus 5 GB of AlphaFold2 weights in `model_weights/openfold/params/`.
  `esmfold_structure` and `alphafold_structure` cover most structure questions
  without it.
- `predict_genomic_tracks` needs [alphagenome-pytorch](https://github.com/genomicsxai/alphagenome-pytorch)
  installed from source and its weights (`model_all_folds.safetensors` from
  [Hugging Face](https://huggingface.co/gtca/alphagenome_pytorch)) in
  `model_weights/alphagenome_pytorch/`.
- `td2_gene_prediction` needs [TD2](https://github.com/Markusjsommer/TD2)
  (`conda install -c bioconda td2`) with `TD2.LongOrfs` and `TD2.Predict` on your
  `PATH`. It is not in the `full` environment because it would replace that
  environment's PyTorch build.

`search_interpro_domains` can also use a local
[InterProScan](https://interproscan-docs.readthedocs.io) for sequences that EBI's
precomputed matches don't cover: set `interproscan` in `sequora_site.toml`.
Otherwise it submits a job to EBI.

## Good to know

- **Sequences leave your machine.** The agent sends your sequence and
  question to the Claude API, and many tools send the sequence to public
  services such as EBI, NCBI, UniProt, the ESM Atlas, Foldseek and ColabFold. Do
  not use Sequora on sequences you are not allowed to share with these services.
- **Confidence scores.** The confidence calibration fitted in the paper applies
  to Claude Sonnet 4.6 with the standard system prompt, so only the
  `paper_sonnet_4_6` preset will receive calibrated scores. With the default Sonnet 5.5,
  the scores are the agent's own, and `confidence_calibration` in the result
  says which applies.
- **Results vary between runs**, as they do with any language model, and depend
  on the database releases you downloaded.
- **Claude Code.** The agent runs inside the Claude Code CLI that ships with the
  `claude-agent-sdk` package, so no separate install is needed. To use another
  installation, set `SEQUORA_CLAUDE_CLI` to its path.

## Tests

The test suite runs without network access and makes no model calls. Tests that
need a dataset you have not downloaded are skipped:

```bash
pixi run -e dev test          # or dev-el7
pixi run -e dev test-net      # also tests that call public web services
```

## Citation

If you use Sequora, please cite our
[preprint](https://www.biorxiv.org/content/10.64898/2026.12.18.774608v1):

```bibtex
@article{mao2026sequora,
  title   = {{Sequora}: Decoding biological sequences through agentic reasoning},
  author  = {Mao, Alan and Zhang, Harrison G. and Lew-Smith, Jodi and Gao, Yifan and
             Weng, Shuai and Sonnenburg, Justin and Sherlock, Gavin and Walker, Nia and Zou, James Y.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.18.774608},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.18.774608v1}
}
```

Questions and bug reports: please open an
[issue](https://github.com/am12/sequora-code/issues), or write to me
(alanmao@stanford.edu).

## License

Sequora is released under the [MIT License](LICENSE). The datasets that
`sequora datalake download` fetches keep their own terms; in particular,
AlphaMissense is licensed for non-commercial use only (CC BY-NC-SA 4.0).
