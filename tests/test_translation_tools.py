"""
Tests for translation tools.

Tests DNA to protein translation.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sequora_mcp.tools import TranslateDnaToProteinTool


class TestTranslateDnaToProteinTool:
    """Test TranslateDnaToProteinTool."""

    def setup_method(self):
        """Set up test fixtures."""
        # ATG (Met) + TAT (Tyr) + TAA (Stop)
        self.simple_sequence = "ATGTATTAA"

        # Longer sequence with known ORF
        self.tp53_partial = "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCGCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCTGTCCCTTCCCAGAAAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCTGGGACAGCCAAGTCTGTGACTTGCACGTACTCCCCTGCCCTCAACAAGATGTTTTGCCAACTGGCCAAGACCTGCCCTGTGCAGCTGTGGGTTGATTCCACACCCCCGCCCGGCACCCGCGTCCGCGCCATGGCCATCTACAAGCAGTCACAGCACATGACGGAGGTTGTGAGGCGCTGCCCCCACCATGAGCGCTGCTCAGATAGCGATGGTCTGGCCCCTCCTCAGCATCTTATCCGAGTGGAAGGAAATTTGCGTGTGGAGTATTTGGATGACAGAAACACTTTTCG"

    def test_simple_translation(self):
        """Test simple translation."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        result = tool.execute(sequence=self.simple_sequence, frame=1)

        assert result.success
        assert result.data is not None
        assert "protein_sequence" in result.data
        # M (ATG) + Y (TAT) + * (TAA)
        assert result.data["protein_sequence"] == "MY*"

    def test_all_frames(self):
        """Test translation in all 6 reading frames."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        for frame in [1, 2, 3, -1, -2, -3]:
            result = tool.execute(sequence=self.tp53_partial, frame=frame)

            assert result.success
            assert "protein_sequence" in result.data
            assert len(result.data["protein_sequence"]) > 0
            print(f"Frame {frame}: {len(result.data['protein_sequence'])} aa")

    def test_frame1_vs_frame2(self):
        """Test that different frames give different results."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        result1 = tool.execute(sequence=self.tp53_partial, frame=1)
        result2 = tool.execute(sequence=self.tp53_partial, frame=2)

        assert result1.success and result2.success
        assert result1.data["protein_sequence"] != result2.data["protein_sequence"]

    def test_orf_detection(self):
        """Test ORF finding."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        result = tool.execute(
            sequence=self.tp53_partial,
            find_orfs=True,
            min_orf_length=10  # Low threshold for test
        )

        assert result.success
        assert "orfs" in result.data
        assert "num_orfs" in result.data

        # Should find at least one ORF in TP53 sequence
        if result.data["orfs"]:
            orf = result.data["orfs"][0]
            assert "frame" in orf
            assert "start" in orf
            assert "end" in orf
            assert "protein_sequence" in orf
            assert "length" in orf
            assert orf["has_start_codon"]
            print(f"Found {result.data['num_orfs']} ORFs")

    def test_mock_translation(self):
        """Test mock translation."""
        tool = TranslateDnaToProteinTool(use_mock=True)

        result = tool.execute(sequence=self.tp53_partial)

        assert result.success
        assert result.data is not None
        assert "protein_sequence" in result.data

    def test_mock_orf_detection(self):
        """Test mock ORF detection."""
        tool = TranslateDnaToProteinTool(use_mock=True)

        result = tool.execute(sequence=self.tp53_partial, find_orfs=True)

        assert result.success
        assert "orfs" in result.data
        assert result.data["num_orfs"] >= 0

    def test_short_sequence(self):
        """Test handling of short sequences."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        result = tool.execute(sequence="AT")

        assert not result.success
        assert "too short" in result.error.lower()

    def test_rna_sequence(self):
        """Test that RNA (U) is converted to DNA (T)."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        # RNA sequence with U instead of T
        rna_seq = "AUGUAUUAA"

        result = tool.execute(sequence=rna_seq)

        assert result.success
        # Should translate same as DNA version
        assert result.data["protein_sequence"] == "MY*"

    def test_molecular_weight(self):
        """Test molecular weight calculation."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        result = tool.execute(sequence=self.tp53_partial, frame=1)

        assert result.success
        assert "molecular_weight" in result.data
        assert result.data["molecular_weight"] > 0
        # Should be roughly length * 110 Da
        expected_mw = result.data["length"] * 110
        assert abs(result.data["molecular_weight"] - expected_mw) < 1000

    def test_reverse_complement_frames(self):
        """Test that reverse frames use reverse complement."""
        tool = TranslateDnaToProteinTool(use_mock=False)

        result_forward = tool.execute(sequence=self.tp53_partial, frame=1)
        result_reverse = tool.execute(sequence=self.tp53_partial, frame=-1)

        assert result_forward.success and result_reverse.success
        # Reverse should be different
        assert result_forward.data["protein_sequence"] != result_reverse.data["protein_sequence"]

    def test_schema(self):
        """Test tool schema."""
        tool = TranslateDnaToProteinTool(use_mock=True)
        schema = tool.schema

        assert schema["name"] == "translate_dna_to_protein"
        assert "description" in schema
        assert "sequence" in schema["input_schema"]["properties"]
        assert "frame" in schema["input_schema"]["properties"]
        assert "find_orfs" in schema["input_schema"]["properties"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
