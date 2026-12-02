"""Drug therapeutic class mapping via suffix rules and explicit lookup.

Provides intermediate reward signal for drug predictions: two drugs in the same
therapeutic class get a 0.5 reward (analogous to ICD chapter matching for diagnoses).
"""

from typing import Optional


# Suffix-based classification (covers ~80% of common drugs)
DRUG_SUFFIX_CLASSES = {
    "statin": "HMG-CoA reductase inhibitors",
    "pril": "ACE inhibitors",
    "sartan": "ARBs",
    "olol": "Beta blockers",
    "dipine": "Calcium channel blockers",
    "thiazide": "Thiazide diuretics",
    "semide": "Loop diuretics",
    "cillin": "Penicillins",
    "mycin": "Macrolides",
    "oxacin": "Fluoroquinolones",
    "cycline": "Tetracyclines",
    "azole": "Azole antifungals",
    "prazole": "Proton pump inhibitors",
    "tidine": "H2 blockers",
    "gliptin": "DPP-4 inhibitors",
    "gliflozin": "SGLT2 inhibitors",
    "formin": "Biguanides",
    "parin": "Anticoagulants (heparins)",
    "barb": "Barbiturates",
    "pam": "Benzodiazepines",
    "lam": "Benzodiazepines",
    "setron": "5-HT3 antagonists",
    "lukast": "Leukotriene antagonists",
    "sterone": "Corticosteroids",
    "olone": "Corticosteroids",
    "asone": "Corticosteroids",
    "onide": "Corticosteroids",
    "phylline": "Xanthines",
    "terol": "Beta-2 agonists",
    "caine": "Local anesthetics",
    "navir": "Protease inhibitors",
    "vudine": "NRTIs",
    "mab": "Monoclonal antibodies",
    "nib": "Kinase inhibitors",
    "afil": "PDE5 inhibitors",
}

# Explicit lookup for drugs that don't follow suffix patterns
EXPLICIT_CLASSES = {
    "insulin": "Insulins",
    "heparin": "Anticoagulants (heparins)",
    "warfarin": "Vitamin K antagonists",
    "aspirin": "NSAIDs",
    "ibuprofen": "NSAIDs",
    "naproxen": "NSAIDs",
    "acetaminophen": "Analgesics (non-opioid)",
    "morphine": "Opioids",
    "fentanyl": "Opioids",
    "hydromorphone": "Opioids",
    "oxycodone": "Opioids",
    "methadone": "Opioids",
    "furosemide": "Loop diuretics",
    "hydrochlorothiazide": "Thiazide diuretics",
    "vancomycin": "Glycopeptide antibiotics",
    "metformin": "Biguanides",
    "amiodarone": "Antiarrhythmics",
    "digoxin": "Cardiac glycosides",
    "levothyroxine": "Thyroid hormones",
    "albuterol": "Beta-2 agonists",
    "epinephrine": "Catecholamines",
    "norepinephrine": "Catecholamines",
    "dopamine": "Catecholamines",
    "propofol": "IV anesthetics",
    "midazolam": "Benzodiazepines",
    "lorazepam": "Benzodiazepines",
    "diazepam": "Benzodiazepines",
    "phenytoin": "Anticonvulsants",
    "levetiracetam": "Anticonvulsants",
    "gabapentin": "Anticonvulsants",
}


def get_drug_class(name: str) -> Optional[str]:
    """Get the therapeutic class for a drug name.

    Checks explicit dictionary first, then suffix rules. Case-insensitive.

    Returns:
        Therapeutic class string, or None if no match.
    """
    name_lower = name.strip().lower()

    # Explicit lookup first
    if name_lower in EXPLICIT_CLASSES:
        return EXPLICIT_CLASSES[name_lower]

    # Suffix-based lookup (longest suffix match)
    best_match = None
    best_len = 0
    for suffix, drug_class in DRUG_SUFFIX_CLASSES.items():
        if name_lower.endswith(suffix) and len(suffix) > best_len:
            best_match = drug_class
            best_len = len(suffix)

    return best_match


def same_drug_class(name1: str, name2: str) -> bool:
    """Check if two drugs belong to the same therapeutic class.

    Returns True only if both drugs have a known class and the classes match.
    """
    cls1 = get_drug_class(name1)
    cls2 = get_drug_class(name2)
    if cls1 is None or cls2 is None:
        return False
    return cls1 == cls2
