"""
Tests for motif and domain search tools.

scan_motifs submits to EBI (InterProScan, with a PROSITE pattern fallback), so
every test that actually runs a scan is marked `network`. Only input handling
that the tool settles locally -- schema, sequence cleaning, length rejection --
runs in the offline suite.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sequora_mcp.tools import ScanMotifsTool

# Partial TP53, long enough for a real scan.
TP53 = ("MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQ"
        "KTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNL"
        "RVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPG"
        "STKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD")


class TestScanMotifsSchema:
    """Input handling resolved locally, with no request to EBI."""

    def test_schema(self):
        schema = ScanMotifsTool().schema

        assert schema["name"] == "scan_motifs"
        assert "description" in schema
        assert "input_schema" in schema
        assert "sequence" in schema["input_schema"]["properties"]

    def test_sequence_below_minimum_length_is_rejected_locally(self):
        """Too-short sequences fail before anything is submitted."""
        tool = ScanMotifsTool()

        for length in (5, 9):
            result = tool.execute(sequence="A" * length)
            assert not result.success
            assert "short" in str(result.error).lower()

    def test_short_sequence(self):
        result = ScanMotifsTool().execute(sequence="MEEP")

        assert not result.success or "short" in str(result.data).lower()


@pytest.mark.network
class TestScanMotifsLive:
    """Real scans against EBI; minutes per call when the queue is busy."""

    def test_motif_scan_returns_the_documented_structure(self):
        result = ScanMotifsTool().execute(sequence=TP53)

        assert result.success
        assert isinstance(result.data["motifs"], list)
        assert isinstance(result.data["domains"], list)
        assert result.data["query_length"] == len(TP53)

        for entry in result.data["motifs"] + result.data["domains"]:
            for field in ("accession", "name", "description", "database", "start", "end"):
                assert field in entry

    def test_sequence_cleaning(self):
        """Spaces and digits are stripped, and the cleaned length is reported."""
        result = ScanMotifsTool().execute(sequence="MEE PQS123DPS VEPPLSQETFSDLWKLL")

        assert result.success
        assert result.data["query_length"] == len("MEEPQSDPSVEPPLSQETFSDLWKLL")

    def test_invalid_characters_are_removed(self):
        result = ScanMotifsTool().execute(sequence="MEEP123QSD@#$PSVEPPLSQETFSDLW")

        assert result.success
        assert result.data["query_length"] == len("MEEPQSDPSVEPPLSQETFSDLW")

    def test_different_sequences(self):
        sequences = [
            "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",  # Hemoglobin
            "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRQYRLKKISKEEKTPGCVKIKKCIIM",  # KRAS
        ]

        for seq in sequences:
            result = ScanMotifsTool().execute(sequence=seq)
            assert result.success
            assert result.data["query_length"] == len(seq)

    def test_prosite_pattern_fallback(self):
        """N-X-S/T glycosylation sites, which the PROSITE fallback also finds."""
        result = ScanMotifsTool().execute(sequence="MEEPQNSTDSVEPPLSQETFSDLWNLTPENNVLSPL")

        assert result.success
        assert isinstance(result.data.get("motifs", []), list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
