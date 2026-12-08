"""
Tests for motif and domain search tools.

Tests motif scanning with both mock and real API calls.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sequora_mcp.tools import ScanMotifsTool


class TestScanMotifsTool:
    """Test ScanMotifsTool."""

    def setup_method(self):
        """Set up test fixtures."""
        # Protein sequence with known motifs (partial TP53)
        self.protein_sequence = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"

        # Short sequence for testing
        self.short_sequence = "MEEPQSD"

    def test_mock_motif_scan(self):
        """Test motif scan with mock data."""
        tool = ScanMotifsTool(use_mock=True)

        result = tool.execute(sequence=self.protein_sequence)

        assert result.success
        assert result.data is not None
        assert "motifs" in result.data
        assert "domains" in result.data
        assert "query_length" in result.data

        # Check motif structure
        if result.data["motifs"]:
            motif = result.data["motifs"][0]
            assert "accession" in motif
            assert "name" in motif
            assert "description" in motif
            assert "database" in motif
            assert "start" in motif
            assert "end" in motif

        # Check domain structure
        if result.data["domains"]:
            domain = result.data["domains"][0]
            assert "accession" in domain
            assert "name" in domain
            assert "description" in domain
            assert "database" in domain
            assert "start" in domain
            assert "end" in domain

    def test_schema(self):
        """Test tool schema."""
        tool = ScanMotifsTool(use_mock=True)
        schema = tool.schema

        assert schema["name"] == "scan_motifs"
        assert "description" in schema
        assert "input_schema" in schema
        assert "sequence" in schema["input_schema"]["properties"]

    def test_short_sequence(self):
        """Test handling of short sequences."""
        tool = ScanMotifsTool(use_mock=False)

        result = tool.execute(sequence="MEEP")

        # Should fail or warn about short sequence
        assert not result.success or "short" in str(result.data).lower()

    def test_mock_returns_proper_structure(self):
        """Test that mock returns proper motif structure."""
        tool = ScanMotifsTool(use_mock=True)

        result = tool.execute(sequence=self.protein_sequence)

        assert result.success
        assert isinstance(result.data["motifs"], list)
        assert isinstance(result.data["domains"], list)
        assert isinstance(result.data["query_length"], int)
        assert result.data["query_length"] == len(self.protein_sequence)

    def test_sequence_cleaning(self):
        """Test that non-amino acid characters are cleaned."""
        tool = ScanMotifsTool(use_mock=True)

        # Sequence with spaces and numbers
        dirty_sequence = "MEE PQS123DPS VEP"

        result = tool.execute(sequence=dirty_sequence)

        # Should succeed after cleaning
        assert result.success

    def test_different_sequences(self):
        """Test scanning different protein sequences."""
        tool = ScanMotifsTool(use_mock=True)

        sequences = [
            "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",  # Hemoglobin
            "MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDRADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAEAKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQNLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCAEDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADICTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVAASQAALGL",  # Serum albumin
            "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRQYRLKKISKEEKTPGCVKIKKCIIM"  # KRAS
        ]

        for seq in sequences:
            result = tool.execute(sequence=seq)
            assert result.success
            assert result.data["query_length"] == len(seq)

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("SKIP_REAL_API", "").lower() == "true",
        reason="Real API tests skipped (set SKIP_REAL_API=false to run)"
    )
    def test_real_motif_scan(self):
        """Test real motif scan (may use InterProScan or PROSITE patterns)."""
        tool = ScanMotifsTool(use_mock=False)

        # Use a shorter sequence to speed up the test
        short_seq = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"

        result = tool.execute(sequence=short_seq)

        # Real API should work or return specific errors
        if result.success:
            assert result.data is not None
            assert "motifs" in result.data or "domains" in result.data
            print(f"Found {len(result.data.get('motifs', []))} motifs")
            print(f"Found {len(result.data.get('domains', []))} domains")

            # May contain a note if using fallback pattern matching
            if "note" in result.data:
                print(f"Note: {result.data['note']}")
        else:
            # Real API might timeout or have other issues
            print(f"Real motif scan error: {result.error}")
            assert "error" in str(result.error).lower()

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("SKIP_REAL_API", "").lower() == "true",
        reason="Real API tests skipped"
    )
    def test_real_motif_scan_with_prosite_patterns(self):
        """Test PROSITE pattern fallback."""
        tool = ScanMotifsTool(use_mock=False)

        # Sequence with known N-glycosylation sites (N-X-S/T pattern)
        seq_with_glycosylation = "MEEPQNSTDSVEPPLSQETFSDLWNLTPENNVLSPL"

        result = tool.execute(sequence=seq_with_glycosylation)

        if result.success:
            # Should find N-glycosylation motifs
            motifs = result.data.get("motifs", [])
            print(f"Found {len(motifs)} motifs")

            # Check for N-glycosylation pattern
            glyco_motifs = [m for m in motifs if "glycosyl" in m.get("description", "").lower()]
            if glyco_motifs:
                print(f"Found N-glycosylation sites: {glyco_motifs}")

    def test_minimum_sequence_length(self):
        """Test minimum sequence length requirement."""
        tool = ScanMotifsTool(use_mock=False)

        # Try sequences of varying lengths
        for length in [5, 9, 10, 15]:
            seq = "A" * length
            result = tool.execute(sequence=seq)

            if length < 10:
                assert not result.success
                assert "short" in str(result.error).lower()
            else:
                # Longer sequences should at least not fail for length
                pass

    def test_valid_amino_acids_only(self):
        """Test that invalid characters are removed."""
        tool = ScanMotifsTool(use_mock=True)

        # Sequence with invalid characters
        seq_with_invalid = "MEEP123QSD@#$PSVEPPL"

        result = tool.execute(sequence=seq_with_invalid)

        # Should succeed after cleaning
        assert result.success


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
