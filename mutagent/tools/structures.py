"""Structure handling for the data-preparation step: read one chain of a PDB file, keep the residues the
feature tools can use, renumber them contiguously, and map dataset residue numbers onto that numbering.

Rules:
- only the first model and alternate location A / 1 are read; modified residues (MSE, SEP, ...) count as
  their standard residue;
- a HETATM residue with a standard name is a free ligand (e.g. the aspartate bound in 3ECA) and is dropped;
- residues missing N, CA or C are dropped, because Foldseek / ProteinMPNN skip them and every later index
  would shift;
- kept residues are renumbered 1..n ("model index"); REMARK 950 MAP lines keep the original numbering.
"""
from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

AA3_TO_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
            "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
            "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "C", "PYL": "K", "HYP": "P",
            "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "CME": "C", "CSD": "C", "KCX": "K"}
AA3_CANONICAL = {"MSE": "MET", "SEC": "CYS", "PYL": "LYS", "HYP": "PRO", "SEP": "SER", "TPO": "THR", "PTR": "TYR",
                 "CSO": "CYS", "CME": "CYS", "CSD": "CYS", "KCX": "LYS"}
STANDARD = {k for k in AA3_TO_1 if k not in AA3_CANONICAL}
BACKBONE = ("N", "CA", "C")


@dataclass
class Residue:
    resseq: int
    icode: str
    resname: str
    lines: list[str] = field(default_factory=list)

    @property
    def aa(self) -> str:
        return AA3_TO_1[self.resname]

    @property
    def label(self) -> str:
        return f"{self.resname}{self.resseq}{self.icode}"

    def missing_backbone(self) -> list[str]:
        atoms = {line[12:16].strip() for line in self.lines}
        return [a for a in BACKBONE if a not in atoms]

    def is_free_ligand(self) -> bool:
        return self.resname in STANDARD and all(line.startswith("HETATM") for line in self.lines)


@dataclass
class Chain:
    """The usable residues of one chain, in model-index order, and what was dropped and why."""
    key: str
    residues: list[Residue]
    dropped: list[dict]

    @property
    def sequence(self) -> str:
        return "".join(r.aa for r in self.residues)

    def index_of(self) -> dict[tuple[int, str], int]:
        return {(r.resseq, r.icode): i for i, r in enumerate(self.residues, start=1)}


def read_chain(pdb_path: str | Path, chain: str, key: str | None = None) -> Chain:
    residues: list[Residue] = []
    by_key: dict[tuple[int, str], Residue] = {}
    for line in Path(pdb_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54 or line[16].strip() not in {"", "A", "1"}:
            continue
        resname = line[17:20].strip().upper()
        if line[21].strip() != chain or resname not in AA3_TO_1:
            continue
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        rkey = (resseq, line[26].strip())
        if rkey not in by_key:
            by_key[rkey] = Residue(resseq, rkey[1], resname)
            residues.append(by_key[rkey])
        by_key[rkey].lines.append(line)
    if not residues:
        raise ValueError(f"chain {chain} has no amino-acid residues in {pdb_path}")
    kept, dropped = [], []
    for r in residues:
        if r.is_free_ligand():
            dropped.append({"residue": r.label, "reason": "free amino-acid ligand (HETATM)"})
        elif r.missing_backbone():
            dropped.append({"residue": r.label, "reason": f"missing backbone atoms {''.join(r.missing_backbone())}"})
        else:
            kept.append(r)
    return Chain(key or f"{Path(pdb_path).stem}_{chain}", kept, dropped)


def _standard_tail(line: str) -> bool:
    """Columns 77-80 hold an element symbol and a charge such as '2+' (or nothing). Some supplied models carry other
    text there (e.g. '8248030_WT' after a long identifier), which mkdssp refuses to read."""
    tail = line[66:80].ljust(14)
    element, charge = tail[10:12].strip(), tail[12:14].strip()
    return (element == "" or element.isalpha()) and (charge == "" or (len(charge) == 2 and charge[0].isdigit() and charge[1] in "+-"))


def _element(line: str) -> str:
    """Element of a protein atom from its name (columns 13-16): its first letter, SE for selenomethionine."""
    name = line[12:16].strip()
    if line[17:20] == "MSE" and name.upper().startswith("SE"):
        return "SE"
    return next((c for c in name if c.isalpha()), "X").upper()


def write_chain(chain: Chain, out_path: str | Path, chain_id: str, title: str = "chain-only PDB") -> None:
    """Contiguously renumbered chain PDB with the original numbering kept in REMARK 950 MAP lines."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serial, lines = 1, [f"REMARK 950 {title}", "REMARK 950 Residues renumbered contiguously; original PDB insertion codes removed"]
    for idx, r in enumerate(chain.residues, start=1):
        lines.append(f"REMARK 950 MAP MODEL_INDEX {idx} ORIG_CHAIN {chain_id} ORIG_RESSEQ {r.resseq} "
                     f"ORIG_INSCODE {r.icode or '.'} ORIG_RESNAME {r.resname}")
        name = AA3_CANONICAL.get(r.resname, r.resname)
        for line in r.lines:
            # coordinates, occupancy and B-factor as given; a non-standard tail is replaced by the element symbol
            tail = line[27:] if _standard_tail(line) else f"{line[27:66]:<39s}          {_element(line):>2s}"
            lines.append(f"ATOM  {serial:5d} {line[12:16]} {name:>3s} {chain_id:1s}{idx:4d} {tail}")
            serial += 1
    out_path.write_text("\n".join(lines) + "\nTER\nEND\n", encoding="utf-8")


def global_align(reference: str, model: str) -> list[int | None]:
    """0-based reference positions -> 0-based model positions (match +3, mismatch -3, gap -2)."""
    n, m = len(reference), len(model)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0], trace[i][0] = -2 * i, "up"
    for j in range(1, m + 1):
        score[0][j], trace[0][j] = -2 * j, "left"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score[i - 1][j - 1] + (3 if reference[i - 1] == model[j - 1] else -3)
            up, left = score[i - 1][j] - 2, score[i][j - 1] - 2
            best = max(diag, up, left)
            score[i][j], trace[i][j] = best, "diag" if best == diag else ("up" if best == up else "left")
    mapping: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and trace[i][j] == "diag":
            mapping[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif j == 0 or (i > 0 and trace[i][j] == "up"):
            i -= 1
        else:
            j -= 1
    return mapping


DOWNLOAD_ATTEMPTS, DOWNLOAD_PAUSE = 3, 5   # a busy server is retried; a missing entry is not
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/"


def alphafold_url(accession: str) -> str:
    """Address of the current AlphaFold model of an accession. The database re-releases its models under new version
    numbers (v4, v6, ...), so the version is asked for rather than assumed. FileNotFoundError when the database holds
    no model for that protein (not everything is in it, e.g. phage proteins)."""
    try:
        with urllib.request.urlopen(ALPHAFOLD_API + accession.upper(), timeout=60) as response:
            entries = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 422):
            raise FileNotFoundError(f"AlphaFold has no model for {accession}") from exc
        raise RuntimeError(f"cannot ask AlphaFold about {accession}: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"cannot ask AlphaFold about {accession}: {exc}") from exc
    url = (entries or [{}])[0].get("pdbUrl")
    if not url:
        raise FileNotFoundError(f"AlphaFold lists no PDB-format model for {accession}")
    return url


def chains_in(path: str | Path) -> list[str]:
    """Chain ids with atoms in a structure file, in the order they appear."""
    out: list[str] = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) > 21 and line[21] not in out:
            out.append(line[21])
    return out


def _models_naming(folder: Path, accession: str) -> list[Path]:
    """AlphaFold model files in `folder` whose DBREF record names the accession. The database keeps the models of
    some providers under an entity number instead of the accession (AF-0000000365986388-model_v1.pdb is the model
    of P26748), so the name of such a file does not say whose model it is, and without this look into the file the
    database would be asked again at every preparation."""
    out = []
    for path in sorted(folder.glob("AF-*.pdb")):
        with open(path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith(("ATOM  ", "HETATM", "MODEL ")):
                    break
                fields = line.split()
                if fields[:1] == ["DBREF"] and len(fields) > 6 and fields[5] == "UNP" and fields[6] == accession.upper():
                    out.append(path)
                    break
    return out


def structure_path(source: str, ident: str, folder: str | Path, allow_download: bool = False) -> Path:
    """Local file for a PDB code (source "pdb"), a UniProt accession (source "alphafold") or a structure supplied
    with the dataset under its own identifier (source "local", <ident>.pdb, e.g. predicted models named by
    a protein id). Files already in `folder` are used as they are; pdb and alphafold files are downloaded only
    when allow_download is set, and local ones never.

    A download that fails for a reason that will not change (the entry has no file of this format: 404 / 410) raises
    FileNotFoundError, so preparation marks those rows structure_missing and the QC gate reports them instead of the
    run dying on one entry. A busy or unreachable server is retried, then raised with the identifier named."""
    folder = Path(folder)
    if source == "alphafold":   # the model file carries a version that changes, so ask for the current one
        cached = sorted(folder.glob(f"AF-{ident.upper()}-F1-model_v*.pdb")) or _models_naming(folder, ident)
        if cached:
            return cached[-1]
        if not allow_download:
            raise FileNotFoundError(f"no AlphaFold model for {ident} in {folder} and downloads are not allowed")
        url = alphafold_url(ident)
        path = folder / url.rsplit("/", 1)[-1]
    else:
        path = folder / ({"pdb": f"{ident.upper()}.pdb"}.get(source, f"{ident}.pdb"))
        if path.exists():
            return path
        if source == "local":
            raise FileNotFoundError(f"{path} is missing (structures of source 'local' come with the dataset)")
        if not allow_download:
            raise FileNotFoundError(f"{path} is missing and downloads are not allowed for this run")
        url = f"https://files.rcsb.org/download/{ident.upper()}.pdb"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            # some model files arrive gzip-compressed under their .pdb name (AlphaFold models of other providers)
            tmp.write_bytes(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                raise FileNotFoundError(f"{ident} has no file at {url} (HTTP {exc.code})") from exc
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise RuntimeError(f"cannot download {ident} from {url}: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise RuntimeError(f"cannot download {ident} from {url}: {exc}") from exc
        time.sleep(DOWNLOAD_PAUSE * (attempt + 1))
    tmp.replace(path)
    return path
