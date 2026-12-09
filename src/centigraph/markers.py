"""Marker-name harmonisation to the shared vocabulary [paper 3.2: 152 marker names].

The paper does not list the 152 names (UNSPECIFIED). The vocabulary is built from the corpus: every source channel
name is canonicalised (fluorophore / cycle prefixes removed, case and punctuation folded, aliases merged), nuclear
stains map to one name, and the vocabulary is the sorted set of canonical names (written to configs/vocab.tsv).
"""
import re

NUCLEAR = 'NUCLEAR'
NUCLEAR_PAT = re.compile(r'^(DAPI|HOECHST|HOCHST|DNA|NUCLEI|NUCLEAR|SYTO|DRAQ5|HISTONEH3|H3|IRIDIUM|IR191|IR193)\d*$')
SKIP_PAT = re.compile(r'^(BLANK|EMPTY|AF|AUTOFLUORESCENCE|BACKGROUND|CH\d+|NONE|CY\d|FITC|TRITC|TXRED|CHANNEL\d+)$')

ALIASES = {
    'CD3E': 'CD3', 'CD3EPSILON': 'CD3',
    'PANCK': 'PANCK', 'PANCYTOKERATIN': 'PANCK', 'CK': 'PANCK', 'KERATIN': 'PANCK', 'CYTOKERATIN': 'PANCK',
    'PANKERATIN': 'PANCK', 'AE1AE3': 'PANCK',
    'SMA': 'SMA', 'ASMA': 'SMA', 'SMAA': 'SMA', 'SMACTIN': 'SMA', 'ALPHASMA': 'SMA', 'ACTA2': 'SMA',
    'HLADR': 'HLADR', 'HLADRDPDQ': 'HLADR',
    'ECAD': 'ECAD', 'ECADHERIN': 'ECAD', 'CDH1': 'ECAD',
    'FOXP3': 'FOXP3', 'KI67': 'KI67', 'MKI67': 'KI67',
    'COLLAGENIV': 'COLIV', 'COLLAGEN4': 'COLIV', 'COLIV': 'COLIV', 'COL4': 'COLIV',
    'COLLAGENI': 'COLI', 'COLLAGEN1': 'COLI',
    'GRANZYMEB': 'GZMB', 'GRAZYMEB': 'GZMB', 'GZMB': 'GZMB',
    'PD1': 'PD1', 'CD279': 'PD1', 'PDL1': 'PDL1', 'CD274': 'PDL1',
    'LYVE1': 'LYVE1', 'PODOPLANIN': 'PDPN', 'PDPN': 'PDPN', 'D240': 'PDPN',
    'VIMENTIN': 'VIM', 'VIM': 'VIM', 'DESMIN': 'DES', 'DES': 'DES',
    'BCL2': 'BCL2', 'BCL6': 'BCL6', 'CD45RA': 'CD45RA', 'CD45RO': 'CD45RO', 'CD45': 'CD45', 'PTPRC': 'CD45',
    'BETACATENIN': 'CTNNB1', 'BCATENIN': 'CTNNB1', 'TCF1': 'TCF7', 'TCF7': 'TCF7',
    'MPO': 'MPO', 'CD11B': 'CD11B', 'CD11C': 'CD11C', 'IDO': 'IDO1', 'IDO1': 'IDO1',
    'PODOPLAN': 'PDPN', 'CATENIN': 'CTNNB1', 'CCR4CD194': 'CCR4', 'CD194': 'CCR4', 'MUC1EMA': 'MUC1', 'EMA': 'MUC1',
    'TCRGAMMADELTA': 'TCRGD', 'TCRGD': 'TCRGD', 'TCRBETA': 'TCRB', 'TCRB': 'TCRB', 'CD8ALPHA': 'CD8', 'CD8A': 'CD8',
    'EPCAM': 'EPCAM', 'CD326': 'EPCAM', 'CD31': 'CD31', 'PECAM1': 'CD31',
}

PREFIX = re.compile(r'^[A-Za-z]{1,4}\d{3}[A-Za-z]?\s*[:_-]\s*')        # fluorophore "AF532:", "eF660:", "BL750:"
CYCLE = re.compile(r'^(CYCLE|CYC|C|R|ROUND)\d+[_:\- ]+', re.I)
SUFFIX = re.compile(r'[_\- ](V\d|CLONE.*|ANTIBODY|STAIN|(AF|DL|BL|EF|CF|BV)\d{3}|FITC|TRITC)$', re.I)   # "CD20_AF488"
PANEL = re.compile(r'^P\d+\s+')                                       # "P7 IRF4 FITC" (IBEX panel tag)


def canonical(name: str) -> str | None:
    """Canonical marker name, NUCLEAR for nuclear stains, or None for non-marker channels."""
    s = name.strip()
    try:                                               # undo UTF-8 read as Latin-1 ("TCR-Î³/Î´")
        s = s.encode('latin1').decode('utf8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    for g, r in (('α', 'ALPHA'), ('β', 'BETA'), ('γ', 'GAMMA'), ('δ', 'DELTA'), ('κ', 'KAPPA'), ('λ', 'LAMBDA')):
        s = s.replace(g, r)
    if ' - ' in s:                                     # "CD44 - stroma" (Schurch CODEX channel names)
        s = s.split(' - ')[0]
    if re.match(r'^\s*(HOECHST|DAPI)', s, re.I):        # "Hoechst:Cycle4_Nucle"
        return NUCLEAR
    if ':' in s:                                       # "AF532:CD3", "Hoechst:Cycle1_Nuclei"
        head, tail = s.split(':', 1)
        s = tail if tail.strip() else head
    s = PREFIX.sub('', s)
    s = PANEL.sub('', s)
    s = CYCLE.sub('', s)
    s = SUFFIX.sub('', s)
    s = re.sub(r'\(.*?\)', '', s)
    k = re.sub(r'[^A-Za-z0-9]', '', s).upper()
    k = re.sub(r'^ANTI', '', k)
    if not k or SKIP_PAT.match(k) or k.startswith(('EMPTY', 'BLANK')):
        return None
    if NUCLEAR_PAT.match(k) or k.startswith(('DAPI', 'HOECHST')):
        return NUCLEAR
    return ALIASES.get(k, k)
