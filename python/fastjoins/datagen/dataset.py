import pandas as pd
from typing import List, Dict, Any, Optional


# ==========================================================================
# Dataset: tables + how they join + manifest
# ==========================================================================
class Dataset:
    """
    One generated workload.

    tables   : table name -> DataFrame (stored once, even if a query uses it twice)
    query    : [{'name': 'R2', 'table': 'R', 'attrs': {'A': 'C', 'B': 'B'}}, ...]
               attrs maps each table column to its query variable, so a self-join
               can reuse one table under different variable names
    plan     : pairwise steps for binary algorithms, in the old executor format
               [{'left': 'R', 'right': 'S', 'on': ['B']}, {'left': 'step_0', ...}]
    manifest : parameters, seed, measured statistics, exact output size
    """
    def __init__(
        self,
        name: str,
        shape: str,
        tables: Dict[str, pd.DataFrame],
        query: List[Dict[str, Any]],
        plan: List[Dict[str, Any]],
        params: Dict[str, Any],
        manifest: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.shape = shape
        self.tables = tables
        self.query = query
        self.plan = plan
        self.params = params
        self.manifest = manifest or {}

    def relation(self, query_name: str) -> pd.DataFrame:
        """The table behind one query relation, with columns renamed to variable names."""
        for rel in self.query:
            if rel['name'] == query_name:
                return self.tables[rel['table']].rename(columns=rel['attrs'])
        raise KeyError(f"no relation '{query_name}' in dataset '{self.name}'")

    def lftj_query(self) -> List[Dict[str, Any]]:
        """The query in ZeroCopyLFTJEngine / fastjoins.run multiway format."""
        return [
            {'name': rel['name'], 'attrs': list(rel['attrs'].values()), 'table': self.relation(rel['name'])}
            for rel in self.query
        ]

    def variables(self) -> List[str]:
        seen: List[str] = []
        for rel in self.query:
            for var in rel['attrs'].values():
                if var not in seen:
                    seen.append(var)
        return seen

    def __repr__(self) -> str:
        sizes = {name: len(df) for name, df in self.tables.items()}
        return f"Dataset({self.name!r}, shape={self.shape!r}, tables={sizes})"
