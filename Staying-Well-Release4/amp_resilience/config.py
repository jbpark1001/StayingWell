"""Release 4.0 analysis definitions."""
PRESCIENT_SITES = {"ME", "GW", "SG", "CP", "JE", "CG", "LS", "BM", "HK", "ST"}

# ---- valid score ranges; values outside are treated as missing (AMP SCZ uses -300, -900, -999, 999 codes) ----
RANGES = {
    "pss": (0, 40),            # Perceived Stress Scale-10 total
    "oasis": (0, 20),          # Overall Anxiety Severity and Impairment Scale total
    "pos": (0, 200),           # PSYCHS positive symptom total
    "sleep_quality": (8, 40),  # PROMIS sleep total (higher = better in this release)
    "iq": (40, 160),           # estimated full-scale IQ
}

# ---- load (adversity + perceived stress; depression deliberately excluded) ----
LOAD_ITEMS = ["ctq", "life_events", "discrim", "pss"]
ADVERSITY_ITEMS = ["ctq", "life_events", "discrim"]

# ---- resource score: non-stress resources (sign: +1 = higher is more resource; -1 = higher is less) ----
RESOURCE_ITEMS = {
    "lonely_emotional": -1,
    "lonely_social": -1,
    "pleasure_anticipatory": +1,
    "sleep_quality": +1,
    "neg_asociality": -1,
    "pos": -1,
}

LABELS = {
    "resource_score": "Resource score (6 items)", "lonely_emotional": "Emotional loneliness", "lonely_social": "Social loneliness",
    "pleasure_anticipatory": "Anticipatory pleasure", "sleep_quality": "Sleep quality", "neg_asociality": "Asociality",
    "pos": "Attenuated psychotic symptoms", "iq": "IQ", "emotion_recognition": "Emotion recognition", "pss": "Perceived stress",
    "adversity": "Adversity (trauma, life events, discrimination)", "cognition_composite": "Cognition composite",
    "attention": "Sustained attention", "working_memory": "Working memory", "visual_memory": "Visual object memory",
    "verbal_memory": "Verbal list learning", "processing_speed": "Processing speed", "motor_speed": "Motor speed",
}



COG_DOMAINS = ["emotion_recognition", "attention", "working_memory", "visual_memory", "verbal_memory", "processing_speed"]

# ---- medication history (medhi01, screening); indication codes from the NDA data dictionary ----
MED_INDICATION = {1: "sleep problems", 2: "restlessness", 3: "agitation", 4: "elevated mood", 5: "depression",
                  6: "anxiety", 7: "psychotic symptoms", 8: "other"}


N_IMPUTATIONS = 20
SEED = 20261211
