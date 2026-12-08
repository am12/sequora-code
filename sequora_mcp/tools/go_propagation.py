"""
GO term propagation utilities.

Loads GO ontology and propagates GO terms to include all ancestor terms.
"""
import re
from pathlib import Path
from typing import Dict, Set, List
from functools import lru_cache

from sequora_mcp.paths import DATA_DIR, SEQUORA_HOME


class GOOntology:
    """GO ontology loader and propagation engine."""

    def __init__(self, obo_file: str):
        """
        Initialize GO ontology from OBO file.

        Args:
            obo_file: Path to go-basic.obo file
        """
        self.terms: Dict[str, Dict] = {}  # GO:0000001 -> {name, namespace, parents}
        self.children: Dict[str, Set[str]] = {}  # GO:0000001 -> {child1, child2}
        self._load_obo(obo_file)

    def _load_obo(self, obo_file: str):
        """Parse OBO file and build GO graph."""
        if not Path(obo_file).exists():
            raise FileNotFoundError(f"GO ontology file not found: {obo_file}")

        with open(obo_file, 'r') as f:
            current_term = None
            in_term = False

            for line in f:
                line = line.strip()

                if line == "[Term]":
                    # Save previous term
                    if current_term and current_term.get('id'):
                        self._add_term(current_term)

                    # Start new term
                    current_term = {'is_a': [], 'relationship': []}
                    in_term = True

                elif line == "" or line.startswith("["):
                    # End of term or new section
                    if current_term and current_term.get('id'):
                        self._add_term(current_term)
                    in_term = False
                    current_term = None

                elif in_term and current_term is not None:
                    if line.startswith("id:"):
                        current_term['id'] = line.split(":", 1)[1].strip()
                    elif line.startswith("name:"):
                        current_term['name'] = line.split(":", 1)[1].strip()
                    elif line.startswith("namespace:"):
                        namespace = line.split(":", 1)[1].strip()
                        if namespace == "biological_process":
                            current_term['namespace'] = "biological_process"
                        elif namespace == "molecular_function":
                            current_term['namespace'] = "molecular_function"
                        elif namespace == "cellular_component":
                            current_term['namespace'] = "cellular_component"
                    elif line.startswith("is_a:"):
                        # Format: "is_a: GO:0000001 ! term name"
                        match = re.match(r'is_a:\s*(GO:\d+)', line)
                        if match:
                            current_term['is_a'].append(match.group(1))
                    elif line.startswith("relationship: part_of"):
                        # Format: "relationship: part_of GO:0000001 ! term name"
                        match = re.match(r'relationship:\s*part_of\s*(GO:\d+)', line)
                        if match:
                            current_term['relationship'].append(match.group(1))

            # Don't forget last term
            if current_term and current_term.get('id'):
                self._add_term(current_term)

    def _add_term(self, term_data: Dict):
        """Add parsed term to ontology."""
        go_id = term_data.get('id')
        if not go_id:
            return

        # Store term info
        self.terms[go_id] = {
            'name': term_data.get('name', ''),
            'namespace': term_data.get('namespace', ''),
            'parents': []
        }

        # Collect all parent terms (is_a + part_of relationships)
        parents = term_data.get('is_a', []) + term_data.get('relationship', [])
        self.terms[go_id]['parents'] = parents

        # Build reverse index (children)
        for parent_id in parents:
            if parent_id not in self.children:
                self.children[parent_id] = set()
            self.children[parent_id].add(go_id)

    @lru_cache(maxsize=10000)
    def get_ancestors(self, go_id: str) -> Set[str]:
        """
        Get all ancestor terms (parents) of a GO term.

        Args:
            go_id: GO term ID (e.g., "GO:0006915")

        Returns:
            Set of all ancestor GO IDs including the term itself
        """
        if go_id not in self.terms:
            return {go_id}  # Return just the term if not in ontology

        ancestors = {go_id}  # Include the term itself

        # BFS to find all ancestors
        queue = [go_id]
        visited = {go_id}

        while queue:
            current = queue.pop(0)
            if current not in self.terms:
                continue

            parents = self.terms[current]['parents']
            for parent in parents:
                if parent not in visited:
                    visited.add(parent)
                    ancestors.add(parent)
                    queue.append(parent)

        return ancestors

    def propagate_terms(self, go_terms: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
        """
        Propagate GO terms to include all ancestors.

        Args:
            go_terms: Dict with keys 'biological_process', 'molecular_function', 'cellular_component'
                     Each value is a list of dicts with 'go_id', 'name', 'evidence'

        Returns:
            Propagated GO terms with ancestors added
        """
        result = {
            'biological_process': [],
            'molecular_function': [],
            'cellular_component': []
        }

        # Track which terms we've added (to avoid duplicates)
        seen = {
            'biological_process': set(),
            'molecular_function': set(),
            'cellular_component': set()
        }

        for aspect in ['biological_process', 'molecular_function', 'cellular_component']:
            direct_terms = go_terms.get(aspect, [])

            for term_info in direct_terms:
                go_id = term_info['go_id']

                # Get all ancestors including the term itself
                ancestors = self.get_ancestors(go_id)

                for ancestor_id in ancestors:
                    # Skip if already added
                    if ancestor_id in seen[aspect]:
                        continue

                    # Check namespace matches (ancestors might cross namespaces)
                    if ancestor_id in self.terms:
                        term_namespace = self.terms[ancestor_id]['namespace']
                        if term_namespace != aspect:
                            continue  # Skip terms from wrong namespace

                    # Add ancestor term
                    seen[aspect].add(ancestor_id)

                    # Use original evidence for direct term, otherwise mark as propagated
                    evidence = term_info['evidence'] if ancestor_id == go_id else 'IEA'
                    name = self.terms[ancestor_id]['name'] if ancestor_id in self.terms else term_info.get('name', '')

                    result[aspect].append({
                        'go_id': ancestor_id,
                        'name': name,
                        'evidence': evidence
                    })

        return result


# Global ontology instance (loaded on first use)
_ontology_instance = None


def get_ontology(obo_file: str = None) -> GOOntology:
    """
    Get or create GO ontology instance.

    Args:
        obo_file: Path to go-basic.obo file (optional, uses default if None)

    Returns:
        GOOntology instance
    """
    global _ontology_instance

    if _ontology_instance is None:
        if obo_file is None:
            # Check paths in order of preference
            candidates = [
                str(DATA_DIR / "go-basic.obo"),
                str(SEQUORA_HOME / "benchmark/01_cafa/data/Train/go-basic.obo"),
                str(SEQUORA_HOME / "experiments/cafa/data/Train/go-basic.obo"),
            ]
            obo_file = next((p for p in candidates if Path(p).exists()), candidates[0])

        _ontology_instance = GOOntology(obo_file)

    return _ontology_instance


def propagate_go_terms(go_terms: Dict[str, List[Dict]], obo_file: str = None) -> Dict[str, List[Dict]]:
    """
    Propagate GO terms to include all ancestors.

    Args:
        go_terms: Dict with 'biological_process', 'molecular_function', 'cellular_component'
        obo_file: Optional path to GO ontology file

    Returns:
        Propagated GO terms
    """
    ontology = get_ontology(obo_file)
    return ontology.propagate_terms(go_terms)
