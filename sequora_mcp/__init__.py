"""
Sequora's tool servers: 75 bioinformatics tools across six MCP servers.

    sequence-search        homology search, species identification, genome alignment
    genome-annotation      gene finding, RNA genes, assembly QC, annotation databases
    protein-analysis       function, domains, structure, GO and pathway databases
    variant-regulation     variant effect, regulatory elements, expression
    pathways-disease       interactions, disease associations, drug targets
    literature-utilities   literature search, figures, reports

Each server is a module under ``sequora_mcp.servers`` that the agent starts over
stdio; see ``config/servers.yaml`` for the tools each one offers and the API keys
it can use. Tools run the real service, program or local database, and report when
something they need is missing rather than returning stand-in data.
"""

__version__ = "1.0.0"

from . import execution
from . import middleware
from . import config

__all__ = ["execution", "middleware", "config"]
