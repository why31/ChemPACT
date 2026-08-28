import json
import re
import math
import xml.etree.ElementTree as ET
from typing import List, Union, Optional, Tuple, Any, Dict, Set
from collections import Counter, defaultdict

# Chemical Informatics Libraries
try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit import DataStructs, RDLogger
    RDLogger.DisableLog("rdApp.*")

    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    import pubchempy

    PUBCHEM_AVAILABLE = True
except ImportError:
    PUBCHEM_AVAILABLE = False


VALID_ELEMENTS: Set[str] = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "K", "Ar", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
}


# ==============================================================================
# Helper Functions for Robustness
# ==============================================================================

def _extract_longest_smiles(text: str) -> Optional[str]:
    """
    Attempts to extract the longest valid SMILES string from a noisy text.
    It splits by whitespace and checks validity using RDKit.
    """
    if not RDKIT_AVAILABLE or not text or not isinstance(text, str):
        return None

    # Pre-cleaning: Remove common punctuation that might attach to SMILES
    cleaned_text = text.replace(";", " ").replace(",", " ").replace(":", " ").replace('"', " ").replace("'", " ")
    candidates = cleaned_text.split()

    valid_candidates = []
    for cand in candidates:
        # Heuristic: SMILES usually don't end with periods unless it's a sentence end
        if cand.endswith('.'): cand = cand[:-1]

        # Minimal length check to avoid single letters like 'C' being confused unless valid
        if len(cand) == 0: continue

        try:
            mol = Chem.MolFromSmiles(cand)
            if mol is not None:
                valid_candidates.append(cand)
        except:
            continue

    if not valid_candidates:
        return None

    # Return the longest candidate found
    return max(valid_candidates, key=len)


def _get_mol(input_str: str, extract: bool = True):
    """
    Robustly returns an RDKit Mol object.
    Returns: (Mol object, Error Message)
    """
    if not RDKIT_AVAILABLE:
        return None, "ERROR: RDKit not installed."

    if not input_str or not isinstance(input_str, str):
        return None, "ERROR: Input is empty or not a string."

    # Try direct parsing
    mol = Chem.MolFromSmiles(input_str)
    if mol:
        return mol, None

    # Try extracting if enabled
    if extract:
        extracted = _extract_longest_smiles(input_str)
        if extracted:
            mol = Chem.MolFromSmiles(extracted)
            if mol:
                return mol, None

    return None, f"ERROR: Invalid SMILES string: '{input_str}'"


# ==============================================================================
# 1. Structure Tools
# ==============================================================================

def smiles_eq(str1: str, str2: str) -> Union[bool, str]:
    """
    Check if two SMILES are chemically identical (canonical comparison).
    Returns: True, False, or Error String.
    """
    mol1, err1 = _get_mol(str1)
    mol2, err2 = _get_mol(str2)

    if err1: return err1
    if err2: return err2

    try:
        can1 = Chem.MolToSmiles(mol1, canonical=True)
        can2 = Chem.MolToSmiles(mol2, canonical=True)
        return can1 == can2
    except Exception as e:
        return f"ERROR: RDKit Canonicalization failed: {str(e)}"


def is_canonical_smiles(s: str) -> Union[bool, str]:
    """
    Check if the input string is a valid RDKit Canonical SMILES.
    Strict check: Input must match RDKit's canonical output exactly.
    """
    if not RDKIT_AVAILABLE: return "ERROR: RDKit not installed."

    # We do NOT extract here because strict format check is implied
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return "ERROR: Invalid SMILES string."

    try:
        canonical = Chem.MolToSmiles(mol, canonical=True)
        return s == canonical
    except Exception as e:
        return f"ERROR: RDKit conversion failed: {str(e)}"


def is_valid_smiles(s: str) -> Union[bool, str]:
    """Check if the string contains a valid SMILES."""
    mol, err = _get_mol(s, extract=True)  # Allow extraction for "validity" check in broader text
    if err: return False  # Here, if we can't find a mol, it's False (not valid)
    return True


def smiles2iupac(smiles: str) -> Union[str, None]:
    """Convert SMILES to IUPAC using PubChemPy. Returns IUPAC name or Error String."""
    if not PUBCHEM_AVAILABLE:
        return "ERROR: PubChemPy not installed."

    # Cleaning the SMILES first ensures better hit rate
    clean_smiles = _extract_longest_smiles(smiles) or smiles

    try:
        compounds = pubchempy.get_compounds(clean_smiles, namespace='smiles')
        if compounds and compounds[0].iupac_name:
            return compounds[0].iupac_name
        return "ERROR: No IUPAC name found in PubChem."
    except Exception as e:
        return f"ERROR: PubChem API failure: {str(e)}"


def iupac2smiles(iupac: str) -> Union[str, None]:
    """Convert IUPAC to SMILES using PubChem. Returns SMILES or Error String."""
    if not PUBCHEM_AVAILABLE:
        return "ERROR: PubChemPy not installed."

    try:
        compounds = pubchempy.get_compounds(iupac, namespace='name')
        if compounds and compounds[0].connectivity_smiles:
            return compounds[0].connectivity_smiles
        return "ERROR: No structure found for this name in PubChem."
    except Exception as e:
        return f"ERROR: PubChem API failure: {str(e)}"


def is_isomer(str1: str, str2: str, type: str = 'structural') -> Union[bool, str]:
    """
    Check isomerism.
    Returns: True, False, or Error String.
    """
    mol1, err1 = _get_mol(str1)
    mol2, err2 = _get_mol(str2)
    if err1: return err1
    if err2: return err2

    try:
        f1 = rdMolDescriptors.CalcMolFormula(mol1)
        f2 = rdMolDescriptors.CalcMolFormula(mol2)

        if f1 != f2: return False

        if type == 'structural':
            s1_no_iso = Chem.MolToSmiles(mol1, isomericSmiles=False)
            s2_no_iso = Chem.MolToSmiles(mol2, isomericSmiles=False)
            return s1_no_iso != s2_no_iso

        elif type == 'stereoisomer':
            s1_no_iso = Chem.MolToSmiles(mol1, isomericSmiles=False)
            s2_no_iso = Chem.MolToSmiles(mol2, isomericSmiles=False)
            if s1_no_iso != s2_no_iso: return False  # Must be structural match first

            s1_iso = Chem.MolToSmiles(mol1, isomericSmiles=True)
            s2_iso = Chem.MolToSmiles(mol2, isomericSmiles=True)
            return s1_iso != s2_iso

        return "ERROR: Invalid isomer type specified."

    except Exception as e:
        return f"ERROR: Isomer check failed: {str(e)}"


def tanimoto_similarity(str1: str, str2: str) -> Union[float, str]:
    """Calculate Tanimoto similarity. Returns Float or Error String."""
    mol1, err1 = _get_mol(str1)
    mol2, err2 = _get_mol(str2)
    if err1: return err1
    if err2: return err2

    try:
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=2048)
        return DataStructs.TanimotoSimilarity(fp1, fp2)
    except Exception as e:
        return f"ERROR: Fingerprint calculation failed: {str(e)}"


def contains_substructure(target: str, query_smarts: str) -> Union[bool, str]:
    """Check if target SMILES contains the substructure defined by query SMARTS."""
    mol, err = _get_mol(target)
    if err: return err

    try:
        patt = Chem.MolFromSmarts(query_smarts)
        if patt is None:
            return f"ERROR: Invalid SMARTS string: '{query_smarts}'"
        return mol.HasSubstructMatch(patt)
    except Exception as e:
        return f"ERROR: Substructure match failed: {str(e)}"


# ==============================================================================
# 2. Properties & Counts
# ==============================================================================

def mol_prop(mol_input: str, prop: str) -> Union[int, float, str]:
    """Calculates molecular properties. Returns Value or Error String."""
    mol, err = _get_mol(mol_input)
    if err: return err

    try:
        # --- Physicochemical ---
        if prop == 'logP':
            return Descriptors.MolLogP(mol)
        elif prop == 'weight':
            return Descriptors.MolWt(mol)
        elif prop == 'qed':
            return Descriptors.qed(mol)
        elif prop == 'TPSA':
            return Descriptors.TPSA(mol)
        elif prop in ['mr', 'MR']:
            return Descriptors.MolMR(mol)
        elif prop == 'HBA':
            return Descriptors.NumHAcceptors(mol)
        elif prop == 'HBD':
            return Descriptors.NumHDonors(mol)
        elif prop in ['rot_bonds', 'num_rotatable_bonds']:
            return Descriptors.NumRotatableBonds(mol)
        elif prop == 'ring_count':
            return Descriptors.RingCount(mol)

        # --- Bond Counts ---
        elif prop == 'num_single_bonds':
            return sum([b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds()])
        elif prop == 'num_double_bonds':
            return sum([b.GetBondType() == Chem.BondType.DOUBLE for b in mol.GetBonds()])
        elif prop == 'num_triple_bonds':
            return sum([b.GetBondType() == Chem.BondType.TRIPLE for b in mol.GetBonds()])
        elif prop == 'num_aromatic_bonds':
            return sum([b.GetBondType() == Chem.BondType.AROMATIC for b in mol.GetBonds()])

        # --- Common Atom Counts ---
        atom_map = {
            'num_carbon': 6, 'num_nitrogen': 7, 'num_oxygen': 8, 'num_fluorine': 9,
            'num_phosphorus': 15, 'num_sulfur': 16, 'num_chlorine': 17, 'num_bromine': 35,
            'num_iodine': 53, 'num_boron': 5, 'num_silicon': 14
        }
        if prop in atom_map:
            return sum([atom.GetAtomicNum() == atom_map[prop] for atom in mol.GetAtoms()])

        # --- Functional Groups (SMARTS) ---
        smarts_map = {
            "num_benzene_ring": '[cR1]1[cR1][cR1][cR1][cR1][cR1]1',
            "num_hydroxyl": '[OX2H]',
            "num_aldehyde": '[CX3H1](=O)[#6]',
            "num_ketone": '[#6][CX3](=O)[#6]',
            "num_carboxyl": '[CX3](=O)[OX2H1]',
            "num_ester": '[#6][CX3](=O)[OX2H0][#6]',
            "num_amide": '[NX3][CX3](=[OX1])[#6]',
            "num_amine": '[NX3;H2,H1;!$(NC=O)]',
            "num_nitro": '[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]',
            "num_halo": '[F,Cl,Br,I]',
            "num_nitrile": '[NX1]#[CX2]',
            "num_thiol": '[#16X2H]',
            "num_sulfoxide": '[$([#16X3]=[OX1]),$([#16X3+][OX1-])]',
            "num_sulfone": '[$([#16X4](=[OX1])=[OX1]),$([#16X4+2]([OX1-])[OX1-])]',
            "num_borane": '[BX3]',
            "num_thioether": '[SX2][CX4]'
        }

        if prop in smarts_map:
            patt = Chem.MolFromSmarts(smarts_map[prop])
            if patt: return len(mol.GetSubstructMatches(patt))
            return "ERROR: Invalid Internal SMARTS definition."

        if prop == "num_sulfide":
            patt = Chem.MolFromSmarts('[#16X2H0]')
            matches = len(mol.GetSubstructMatches(patt)) if patt else 0
            patt_ex = Chem.MolFromSmarts('[#16X2H0][#16X2H0]')
            matches_ex = len(mol.GetSubstructMatches(patt_ex)) if patt_ex else 0
            return max(0, matches - matches_ex)

        return f"ERROR: Unsupported property key '{prop}'."

    except Exception as e:
        return f"ERROR: Property calculation failed: {str(e)}"


# ==============================================================================
# 3. Formula & Reaction
# ==============================================================================
def _parse_formula_str_to_dict(formula: str) -> Union[Dict[str, int], None]:
    """
    解析分子式字符串。如果包含非法字符或非元素符号，返回 None。
    """
    if not formula:
        return {}

    # 这一步用于检测是否包含非字母数字的非法垃圾字符（除了空白）
    # 如果包含像 '$', '#', '@' 这种在分子式中不该出现的字符，直接视为无效
    if not re.match(r'^[A-Za-z0-9\s]+$', formula):
        return None

    pattern = re.compile(r"([A-Z][a-z]?)(\d*)")
    atom_counts = defaultdict(int)

    # 找出所有匹配
    matches = pattern.findall(formula)

    # 检查是否覆盖了整个字符串（除去空格）
    # 简单的做法是：我们检查匹配到的元素是否都是合法元素
    if not matches:
        return None

    for element, count in matches:
        if element not in VALID_ELEMENTS:
            return None  # 发现了 "X", "A", "Z" 等非元素符号 -> 解析失败

        num = int(count) if count else 1
        atom_counts[element] += num

    return dict(atom_counts)


def _get_robust_formula_counts(input_str: str) -> Union[Dict[str, int], str]:
    """
    获取原子计数，静音 RDKit 错误日志。
    """
    if not isinstance(input_str, str) or not input_str.strip():
        return f"ERROR: Input is empty or not a string."

    clean_str = input_str.strip()

    # --- 2. 静音 RDKit 日志 (关键修改) ---
    blocker = rdBase.BlockLogs()
    # 从这里开始，RDKit 的 C++ 错误日志不会输出到控制台

    # Path A: 尝试作为 SMILES 解析
    try:
        mol = Chem.MolFromSmiles(clean_str)
    except:
        mol = None

    # 解析成功且非空（防止空字符串被当作 Mol）
    if mol:
        try:
            standard_formula = rdMolDescriptors.CalcMolFormula(mol)
            del blocker  # 恢复日志（可选）
            return _parse_formula_str_to_dict(standard_formula)
        except:
            pass  # 计算失败，继续尝试 Path B

    # 恢复日志对象（虽然 Python GC 会处理，但显式删除是个好习惯）
    del blocker

    # Path B: 尝试作为分子式字符串解析
    counts = _parse_formula_str_to_dict(clean_str)

    if counts is not None:  # 注意这里要判断 None，因为 {} 是合法的（空分子）
        return counts

    # Path C: 彻底失败
    return f"ERROR: Input '{input_str}' is valid neither as SMILES nor as a Molecular Formula (contains invalid elements)."


def formula_eq(str1: str, str2: str) -> Union[bool, str]:
    counts1 = _get_robust_formula_counts(str1)
    if isinstance(counts1, str): return counts1

    counts2 = _get_robust_formula_counts(str2)
    if isinstance(counts2, str): return counts2

    return counts1 == counts2


def reaction_atom_mapping_check(rxn_smiles: str) -> Union[bool, str]:
    """Check stoichiometry balance of a reaction SMILES."""
    if not RDKIT_AVAILABLE: return "ERROR: RDKit not installed."
    if ">>" not in rxn_smiles: return "ERROR: Invalid reaction SMILES format (missing '>>')."

    try:
        reactants, products = rxn_smiles.split('>>')

        # Robustly handle empty sides (though chemically weird, technically unbalanced usually)
        if not reactants.strip() or not products.strip():
            return False

        def count_atoms(smiles_block):
            total_counts = Counter()
            # Split by '.' but handle potential '.' inside component names if any (rare in SMILES)
            for smi in smiles_block.split('.'):
                smi = smi.strip()
                if not smi: continue

                mol, err = _get_mol(smi)
                if err: raise ValueError(f"Invalid component: {smi}")

                mol = Chem.AddHs(mol)
                for atom in mol.GetAtoms():
                    total_counts[atom.GetSymbol()] += 1
            return total_counts

        r_counts = count_atoms(reactants)
        p_counts = count_atoms(products)

        return r_counts == p_counts

    except ValueError as ve:
        return f"ERROR: {str(ve)}"
    except Exception as e:
        return f"ERROR: Reaction mapping failed: {str(e)}"


# ==============================================================================
# 4. Formatting & Comparison
# ==============================================================================

def _try_repair_json(s: str) -> str:
    """Simple heuristic to repair common LLM JSON errors."""
    if s is not str:
        s = str(s)
    s = s.strip()
    # Try to extract JSON block if wrapped in Markdown
    if "```json" in s:
        match = re.search(r'```json(.*?)```', s, re.DOTALL)
        if match: s = match.group(1).strip()
    elif "```" in s:
        match = re.search(r'```(.*?)```', s, re.DOTALL)
        if match: s = match.group(1).strip()

    # Replace single quotes with double quotes (common Python dict vs JSON error)
    # Caution: This is naive and might break strings containing single quotes.
    # A safer way is to use ast.literal_eval if valid python syntax
    try:
        import ast
        return json.dumps(ast.literal_eval(s))
    except:
        pass

    return s


def is_valid_json(s: str) -> bool:
    """Check if string is valid JSON."""
    s_fixed = _try_repair_json(s)
    try:
        json.loads(s_fixed)
        return True
    except:
        return False


def json_structure_check(s: str, keys: List[str]) -> Union[bool, str]:
    """Check if JSON string contains specific keys."""
    s_fixed = _try_repair_json(s)
    try:
        data = json.loads(s_fixed)
        if not isinstance(data, dict):
            return "ERROR: JSON is valid but not an object (dictionary)."
        missing = [k for k in keys if k not in data]
        if missing:
            return False  # Valid JSON, but missing keys -> Logic False
        return True
    except:
        return "ERROR: Invalid JSON string."


def json_eq(str1: str, str2: str) -> Union[bool, str]:
    """Check if two JSON strings represent the same object."""
    s1_fixed = _try_repair_json(str1)
    s2_fixed = _try_repair_json(str2)
    try:
        j1 = json.loads(s1_fixed)
        j2 = json.loads(s2_fixed)
        return j1 == j2
    except:
        return "ERROR: One or both inputs are not valid JSON."


def list_eq(list1: Union[str, List], list2: Union[str, List], mode: str = 'ordered') -> Union[bool, str]:
    """Check equality of two lists. Input can be JSON strings or actual lists."""

    def parse_list(x):
        if isinstance(x, list): return x
        if isinstance(x, str):
            fixed = _try_repair_json(x)
            try:
                val = json.loads(fixed)
                if isinstance(val, list): return val
            except:
                pass
        return None

    l1 = parse_list(list1)
    l2 = parse_list(list2)

    if l1 is None: return f"ERROR: First input is not a valid list: '{str(list1)[:20]}...'"
    if l2 is None: return f"ERROR: Second input is not a valid list: '{str(list2)[:20]}...'"

    if mode == 'ordered':
        return l1 == l2
    elif mode == 'unordered':
        # Use Counter to handle duplicate elements correctly (e.g. [A, A] != [A])
        return Counter(str(x) for x in l1) == Counter(str(x) for x in l2)

    return "ERROR: Invalid mode. Use 'ordered' or 'unordered'."


def num_eq(val1: Union[str, float, int], val2: Union[str, float, int], tolerance: float = 0.05) -> Union[bool, str]:
    """Check numeric equality with tolerance. Robustly extracts numbers from text."""

    def to_float(v):
        if isinstance(v, (int, float)): return float(v)
        if isinstance(v, str):
            # Regex to find the first float/int in string
            match = re.search(r"[-+]?\d*\.\d+|\d+", v)
            if match:
                try:
                    return float(match.group())
                except:
                    pass
        return None

    v1 = to_float(val1)
    v2 = to_float(val2)

    if v1 is None: return f"ERROR: Could not extract number from first value: '{val1}'"
    if v2 is None: return f"ERROR: Could not extract number from second value: '{val2}'"

    if v2 == 0:
        return abs(v1) < 1e-6

    return abs(v1 - v2) / abs(v2) <= tolerance


def is_valid_xml(s: str) -> bool:
    """Check if string is valid XML."""
    try:
        # Wrap in root to handle fragments
        ET.fromstring(f"<root>{s}</root>")
        return True
    except:
        return False


def xml_structure_check(s: str, tags: List[str]) -> Union[bool, str]:
    """Check if XML string contains specific tags."""
    try:
        tree = ET.fromstring(f"<root>{s}</root>")
        found_tags = {elem.tag for elem in tree.iter()}
        return all(tag in found_tags for tag in tags)
    except:
        return "ERROR: Invalid XML string."


# ==============================================================================
# Main Execution / Test Block
# ==============================================================================

if __name__ == "__main__":
    print("Running API Tests...\n")

    # --- 1. Structure Tests ---
    print(f"smiles_eq ('CCO', 'CC(O)'): {smiles_eq('CCO', 'CC(O)')} (Expected: True)")
    print(f"is_canonical_smiles ('CCO'): {is_canonical_smiles('CCO')} (Expected: True)")
    print(f"is_canonical_smiles ('OCC'): {is_canonical_smiles('OCC')} (Expected: False - standard canonical is CCO)")
    print(f"is_valid_smiles ('c1ccccc1'): {is_valid_smiles('c1ccccc1')} (Expected: True)")

    # Note: These rely on external web services or complex tools, might fail if dependencies missing/offline
    print(f"smiles2iupac ('CCO'): {smiles2iupac('CCO')} (Expected: Ethanol or similar)")
    print(f"iupac2smiles ('Ethanol'): {iupac2smiles('Ethanol')} (Expected: CCO)")

    print(f"is_isomer (structural, 'CCO', 'COC'): {is_isomer('CCO', 'COC', 'structural')} (Expected: True)")
    # L-Alanine vs D-Alanine
    l_ala = "N[C@@H](C)C(=O)O"
    d_ala = "N[C@H](C)C(=O)O"
    print(f"is_isomer (stereoisomer, L-Ala, D-Ala): {is_isomer(l_ala, d_ala, 'stereoisomer')} (Expected: True)")

    print(f"tanimoto_similarity ('CCO', 'CC(O)'): {tanimoto_similarity('CCO', 'CC(O)')} (Expected: 1.0)")
    print(f"contains_substructure ('c1ccccc1O', '[OH]'): {contains_substructure('c1ccccc1O', '[OH]')} (Expected: True)")

    # --- 2. Property Tests ---
    test_mol = "c1ccccc1O"  # Phenol
    print(f"\nProperties for Phenol ({test_mol}):")
    print(f"logP: {mol_prop(test_mol, 'logP')}")
    print(f"weight: {mol_prop(test_mol, 'weight')}")
    print(f"HBD: {mol_prop(test_mol, 'HBD')} (Expected: 1)")
    print(f"num_carbon: {mol_prop(test_mol, 'num_carbon')} (Expected: 6)")
    print(f"num_hydroxyl: {mol_prop(test_mol, 'num_hydroxyl')} (Expected: 1)")
    print(f"num_aromatic_bonds: {mol_prop(test_mol, 'num_aromatic_bonds')} (Expected: 6)")
    print(f"num_benzene_ring: {mol_prop(test_mol, 'num_benzene_ring')} (Expected: 1)")

    # --- 3. Formula & Reaction Tests ---
    print(f"\nformula_eq ('CCO', 'C2H6O'): {formula_eq('CCO', 'CCO')}")
    # Ethanol vs Dimethyl Ether
    print(f"SMILES vs SMILES: {formula_eq('CCO', 'COC')}")

    # Case 2: SMILES vs Formula -> Should be True
    print(f"SMILES vs Formula: {formula_eq('CCO', 'C2H6O')}")

    # Case 3: Formula vs Formula (Different formats) -> Should be True
    # C2H6O vs C2H5OH
    print(f"Hill vs Structural: {formula_eq('C2H6O', 'C2H5OH')}")

    # Case 4: Cobalt vs Carbon Monoxide (Case sensitivity) -> Should be False
    print(f"Co vs CO: {formula_eq('Co', 'CO')}")

    # Case 5: Invalid Input -> Should be False
    print(f"Invalid: {formula_eq('XYZ', 'ABC')}")
    # Balanced reaction: CH4 + 2O2 -> CO2 + 2H2O
    rxn_balanced = "C.O=O.O=O>>O=C=O.O.O"
    print(f"reaction_atom_mapping_check (Balanced): {reaction_atom_mapping_check(rxn_balanced)} (Expected: True)")
    rxn_unbalanced = "C.O=O>>O=C=O"
    print(f"reaction_atom_mapping_check (Unbalanced): {reaction_atom_mapping_check(rxn_unbalanced)} (Expected: False)")

    # --- 4. Formatting Tests ---
    json_str = '{"smiles": "CCO", "yield": 95}'
    print(f"\nis_valid_json: {is_valid_json(json_str)} (Expected: True)")
    print(f"json_structure_check: {json_structure_check(json_str, ['smiles', 'yield'])} (Expected: True)")
    print(f"json_eq: {json_eq(json_str, '{\"yield\": 95, \"smiles\": \"CCO\"}')} (Expected: True)")

    list_str = '["A", "B"]'
    print(f"list_eq (ordered): {list_eq(list_str, '[\"A\", \"B\"]')} (Expected: True)")
    print(f"list_eq (unordered): {list_eq(list_str, '[\"B\", \"A\"]', 'unordered')} (Expected: True)")

    print(f"num_eq (95, 96, 0.05): {num_eq(95, 96, 0.05)} (Expected: True)")
    print(f"num_eq (95, 105, 0.05): {num_eq(95, 105, 0.05)} (Expected: False)")

    xml_str = '<molecule><smiles>CCO</smiles></molecule>'
    print(f"is_valid_xml: {is_valid_xml(xml_str)} (Expected: True)")
    print(f"xml_structure_check: {xml_structure_check(xml_str, ['smiles'])} (Expected: True)")

    print("\nAll tests completed.")