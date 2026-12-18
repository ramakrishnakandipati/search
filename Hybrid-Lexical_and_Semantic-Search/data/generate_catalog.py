"""Synthetic catalog + labelled benchmark generator.

Outputs (seeded, deterministic):
  data/catalog.jsonl  - 2,500+ products (consumer lines + industrial parts with tricky SKUs)
  data/queries.jsonl  - labelled queries in three slices: exact_sku, rare_brand, semantic_intent
Relevance labels are graded dicts ``{doc_id: grade}``.
"""
from __future__ import annotations

import argparse
import json
import random
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RARE_BRANDS = ["Krova", "Vexilon", "Norrlandia", "Zentrik", "Quillon", "Brannoch", "Tavrix",
               "Ostrelle", "Myrkwood", "Halvorsen-Pike", "Dravenko", "Lumeris"]
COMMON_BRANDS = ["Apex", "Summit", "Everline", "Northpoint", "Orbit", "Kestrel"]
COUNTRIES = ["Norway", "Germany", "Japan", "Canada", "Czechia", "Finland", "Italy", "Korea"]
COLORS = ["slate grey", "forest green", "ember orange", "midnight blue", "sand", "charcoal", "teal"]
LINES = ["Pro", "Lite", "Trek", "Core", "Max", "Nova", "Edge", "Flex"]
MATERIALS = ["stainless steel", "NBR rubber", "brass", "carbon steel", "polyurethane", "aluminium", "PTFE"]

# (category, noun, description, [semantic queries])
CONSUMER = [
 ("outdoor", "trail running shoes", "Lugged outsoles bite into wet dirt and slick rock so your footing stays sure when the path turns to mud.", ["footwear for muddy trails", "shoes that grip on slippery wet paths"]),
 ("outdoor", "ultralight backpacking stove", "Boils a litre of water in minutes on a tiny canister burner that packs into a cooking pot for long treks.", ["compact burner to cook meals while hiking", "tiny gas cooker for camping trips"]),
 ("outdoor", "waterproof hiking jacket", "Taped seams and a breathable membrane keep downpours out while letting sweat escape on steep climbs.", ["rain protection layer for mountain walks", "coat that keeps me dry in storms"]),
 ("outdoor", "insulated water bottle", "Double-wall vacuum steel keeps drinks icy for a day or steaming for twelve hours.", ["flask that keeps drinks cold all day", "thermos for hot coffee on the go"]),
 ("outdoor", "four-season tent", "Reinforced poles and a low profile shrug off gale-force wind and heavy snow load at high camp.", ["shelter for winter mountaineering", "sleeping shelter that survives blizzards"]),
 ("outdoor", "headlamp", "Hands-free beam with red night mode lights the trail or campsite after dark.", ["light to wear on my forehead for night hiking", "hands free lamp for camping"]),
 ("outdoor", "down sleeping bag", "Goose fill traps warmth in a lightweight mummy cut rated for freezing nights.", ["warm bedding for freezing nights outdoors", "cozy bag to sleep under the stars"]),
 ("outdoor", "water filter pump", "Hollow-fibre cartridge strains out bacteria and protozoa so stream water is safe to sip.", ["make river water safe to drink", "purify drinking water in the wilderness"]),
 ("fitness", "adjustable dumbbell set", "Dial the load from light to heavy in seconds, replacing a whole rack of iron weights in a small apartment.", ["weights I can change quickly for home workouts", "space saving strength training equipment"]),
 ("fitness", "yoga mat", "Dense non-slip cushioning supports poses and protects wrists and knees on hard floors.", ["cushioned surface for stretching and poses", "non slip pad for floor exercises"]),
 ("fitness", "resistance bands", "Stretchy loops in graded tension add load to squats, rehab drills and mobility work.", ["elastic loops for strength training and physical therapy", "stretchy exercise straps"]),
 ("fitness", "foam roller", "Firm cylinder to knead tight muscles and ease soreness after long runs.", ["tool to massage sore muscles after exercise", "roll out tight legs"]),
 ("fitness", "jump rope", "Weighted handles and a speed cable for cardio intervals and boxing footwork.", ["skipping cord for cardio", "cheap way to get my heart rate up"]),
 ("fitness", "fitness tracker watch", "Wrist sensor logs heart rate, sleep stages and steps with a week-long battery.", ["wristband that monitors my heartbeat and sleep", "gadget counting daily steps"]),
 ("kitchen", "cast iron skillet", "Pre-seasoned heavy pan holds heat evenly for searing steak and baking cornbread.", ["heavy pan for searing meat", "old fashioned frying pan that lasts generations"]),
 ("kitchen", "chef knife", "Forged high-carbon blade holds a razor edge for slicing onions and breaking down poultry.", ["sharp blade for chopping vegetables", "all purpose cutting tool for cooking"]),
 ("kitchen", "espresso machine", "Fifteen-bar pump and steam wand pull cafe-style shots and silky milk at home.", ["make cafe style coffee at home", "machine for lattes and cappuccinos"]),
 ("kitchen", "air fryer", "Rapid hot-air circulation crisps fries and wings with almost no oil.", ["cook crispy food without deep frying", "countertop oven for healthier fried snacks"]),
 ("kitchen", "stand mixer", "Planetary beaters knead bread dough and whip cream without tiring your arms.", ["appliance for kneading dough and whipping", "bakers helper for cakes and bread"]),
 ("kitchen", "pressure cooker", "Sealed pot builds steam to tenderise stews and beans in a fraction of normal cooking time.", ["cook beans and stew quickly", "pot that speeds up slow cooked meals"]),
 ("kitchen", "countertop blender", "High-torque motor pulverises ice, frozen fruit and greens into silky smoothies.", ["machine for making smoothies and crushing ice", "puree fruit drinks"]),
 ("home", "robot vacuum", "Self-navigating disc sweeps carpets and hard floors then docks itself to recharge.", ["automatic floor cleaner that runs by itself", "gadget that cleans my carpets while I am away"]),
 ("home", "air purifier", "HEPA filtration scrubs pollen, smoke and dust from the air of a bedroom.", ["clean the air in my room from allergens", "filter for dust and smoke indoors"]),
 ("home", "smart thermostat", "Learns your schedule and trims heating bills by adjusting temperature from your phone.", ["control house temperature from phone to save energy", "programmable heating controller"]),
 ("home", "led desk lamp", "Adjustable colour temperature and a flexible arm reduce eye strain during late study sessions.", ["light for reading at night without tiring eyes", "lamp for my study table"]),
 ("home", "memory foam pillow", "Contoured support cradles the neck and keeps the spine aligned through the night.", ["cushion that helps with neck pain while sleeping", "pillow for better sleep posture"]),
 ("home", "weighted blanket", "Evenly distributed glass beads add gentle pressure that calms restless sleepers.", ["heavy cover that helps me relax and sleep", "calming bedding for anxiety"]),
 ("home", "cordless drill", "Brushless motor and two-speed gearbox drive screws and bore holes without a cord.", ["tool for making holes and driving screws without a plug", "battery powered power tool for diy"]),
 ("tech", "noise cancelling headphones", "Over-ear drivers with adaptive microphones silence engine drone and office chatter.", ["headset to block out airplane noise", "over ear audio that blocks background sound"]),
 ("tech", "mechanical keyboard", "Tactile switches and a sturdy frame make long typing sessions comfortable and precise.", ["clicky typing board for programmers", "keys with satisfying feel for writing all day"]),
 ("tech", "portable power bank", "High-capacity cell recharges phones several times from a pocket-sized brick.", ["battery pack to recharge my phone on the road", "charge devices away from an outlet"]),
 ("tech", "wireless earbuds", "Tiny buds with charging case stream music and calls over Bluetooth for hours.", ["cordless in ear music buds for the gym", "small bluetooth audio for commuting"]),
 ("tech", "4k webcam", "Auto-focus sensor and dual microphones sharpen video calls and streams.", ["camera for video meetings and streaming", "clear picture for zoom calls"]),
 ("tech", "external ssd", "NVMe flash in an aluminium shell moves large files at blazing speed and survives drops.", ["fast drive to back up my photos and videos", "portable storage that is shock resistant"]),
 ("tech", "usb-c hub", "Single plug adds HDMI, Ethernet and card readers to a slim laptop.", ["adapter to connect many devices to my thin laptop", "dongle that adds ports"]),
 ("baby", "convertible car seat", "Five-point harness and side-impact pods protect infants and toddlers on every drive.", ["safe seat for toddler in the vehicle", "child restraint for the back seat"]),
 ("baby", "video baby monitor", "Night-vision camera and two-way audio let parents check on a sleeping infant from another room.", ["watch my newborn from another room", "device to hear and see my sleeping child"]),
 ("baby", "folding stroller", "Folds flat with one hand and rolls over kerbs on suspended wheels.", ["wheeled carriage for walking with an infant", "pushchair that folds up small"]),
 ("pets", "automatic pet feeder", "Timed hopper dispenses portions of kibble while you are at work.", ["dispense dog food on a schedule when I am out", "gadget to feed my cat at fixed times"]),
 ("pets", "orthopedic dog bed", "Supportive foam eases aching joints in older large breeds.", ["comfortable cushion for my elderly dog's joints", "bed for arthritic pets"]),
 ("pets", "cat scratching tower", "Sisal-wrapped posts and perches give indoor cats a place to climb and sharpen claws.", ["stop my kitten from shredding the sofa", "climbing furniture for indoor cats"]),
 ("garden", "raised garden bed", "Cedar frame lifts soil above the ground for easier planting of vegetables and herbs.", ["box to grow vegetables off the ground", "planter for growing herbs in my yard"]),
 ("garden", "robotic lawn mower", "Boundary-wire guided mower trims turf automatically and returns to charge.", ["machine that cuts the grass by itself", "self driving mower for my yard"]),
 ("garden", "drip irrigation kit", "Tubing and emitters deliver water slowly at the root zone to save supply.", ["watering system that saves water for plants", "automatic way to hydrate my flower beds"]),
 ("auto", "dash cam", "Wide-angle recorder loops footage and locks clips on impact as evidence.", ["camera that records my driving for accidents", "video recorder for my car windshield"]),
 ("auto", "portable jump starter", "Lithium pack revives a flat battery without a second vehicle.", ["revive a dead car battery without another car", "emergency booster for a car that will not start"]),
 ("auto", "bike repair stand", "Clamp holds the frame at working height for adjusting gears and brakes.", ["hold my bicycle up while I fix it", "workshop support for tuning a bike"]),
 ("travel", "carry-on spinner suitcase", "Hard-shell case with four silent wheels fits overhead bins and survives baggage handlers.", ["luggage that fits in the airplane cabin", "small rolling bag for short trips"]),
]

INDUSTRIAL = [
 ("hydraulics", "hydraulic seal kit", "Complete repair kit of U-cup, O-rings and backup rings to stop oil weeping from a worn hydraulic cylinder."),
 ("hydraulics", "rod wiper seal", "Polyurethane lip scrapes dirt off the piston rod before it re-enters the gland."),
 ("bearings", "deep groove ball bearing", "Single-row radial bearing with pressed steel cage for electric motors and fans."),
 ("bearings", "tapered roller bearing", "Cone and cup assembly that carries combined radial and axial loads in wheel hubs and gearboxes."),
 ("bearings", "pillow block bearing", "Cast housing with set-screw locking collar to support conveyor shafts."),
 ("valves", "solenoid valve", "Electrically actuated spool valve that switches compressed air or fluid flow on command."),
 ("valves", "ball valve", "Quarter-turn stainless valve for tight shut-off of water, oil or gas lines."),
 ("valves", "check valve", "Spring-loaded poppet permits flow in one direction only and prevents backflow."),
 ("valves", "pressure relief valve", "Adjustable cartridge vents excess pressure to protect pumps and circuits."),
 ("hydraulics", "gear pump", "Positive-displacement pump with meshing gears for steady hydraulic oil delivery."),
 ("filtration", "hydraulic filter element", "Glass-fibre media traps particles down to 10 micron to keep fluid clean."),
 ("filtration", "air filter cartridge", "Pleated paper element removes dust from engine and compressor intake air."),
 ("drives", "v-belt", "Wedge-section rubber belt transmitting power between motor and driven pulleys."),
 ("drives", "timing belt", "Toothed neoprene belt for synchronous drive with no slip."),
 ("drives", "roller chain", "Hardened steel pins and bushings link for heavy duty power transmission."),
 ("drives", "sprocket", "Machined steel toothed wheel meshing with roller chain, bored and keyed."),
 ("drives", "flexible coupling", "Elastomer spider connects two shafts and absorbs misalignment and shock."),
 ("motion", "linear guide rail", "Precision profile rail and carriage give smooth low friction linear motion on machine tools."),
 ("electrical", "proximity sensor", "Inductive sensing head detects metal targets without contact on the production line."),
 ("electrical", "limit switch", "Roller lever actuated switch signals end of travel on machine axes."),
 ("electrical", "contactor relay", "Three-pole magnetic contactor switches motor loads from a low voltage coil."),
 ("electrical", "circuit breaker", "Thermal magnetic breaker trips on overload and short circuit to protect wiring."),
 ("motion", "servo motor", "Brushless motor with encoder feedback for accurate positioning in automation."),
 ("motion", "stepper motor driver", "Microstepping controller drives two-phase stepper motors smoothly."),
 ("drives", "gearbox reducer", "Helical gear reducer multiplies torque and lowers shaft speed."),
 ("pneumatics", "pneumatic cylinder", "Double-acting air cylinder with magnetic piston for clamp and press tasks."),
 ("pneumatics", "quick disconnect coupler", "Push-to-connect coupling joins hoses or air tools without leakage."),
 ("hydraulics", "hose assembly", "Reinforced braided hose with crimped fittings for high pressure fluid."),
 ("fittings", "compression fitting", "Brass ferrule fitting seals tubing without welding."),
 ("instrumentation", "thermocouple probe", "Type K probe measures furnace and process temperature up to 1100 C."),
 ("instrumentation", "pressure transducer", "Stainless diaphragm sensor outputs 4-20 mA proportional to pressure."),
 ("instrumentation", "flow meter", "Turbine meter measures liquid flow rate for dosing and monitoring."),
 ("electrical", "cable gland", "Nylon gland seals and strain-relieves cable at enclosure entry."),
 ("electrical", "terminal block", "Screw clamp DIN-rail terminal for tidy control panel wiring."),
 ("electrical", "fuse cartridge", "Fast-acting glass fuse interrupts current on overload."),
 ("sealing", "heat exchanger gasket", "Nitrile plate gasket seals plate heat exchanger channels."),
]


def _rl(rng: random.Random, n: int = 1) -> str:
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(n))


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _industrial_bases(rng: random.Random, fmt: int, prefix: str, taken: set[str], n: int) -> list[list[str]]:
    """Return n groups of sibling SKUs (3 revisions each) in one of six tricky formats."""
    groups: list[list[str]] = []
    while len(groups) < n:
        if fmt == 0:
            num = _digits(rng, 4)
            grp = [f"PRT-{num}-{r}" for r in "ABC"]
        elif fmt == 1:
            num = _digits(rng, 3)
            grp = [f"{prefix}{num}-REV{r}" for r in (1, 2, 3)]
        elif fmt == 2:
            a, b = _digits(rng, 2), _digits(rng, 4)
            grp = [f"{a}{prefix[0]}-{b}/{r}" for r in "ABC"]
        elif fmt == 3:
            num = _digits(rng, 5)
            grp = [f"{prefix}{num}-{r}" for r in (1, 2, 3)]
        elif fmt == 4:
            num = f"{_digits(rng, 3)}.{_digits(rng, 2)}"
            grp = [f"KX-{num}{r}" for r in "ABC"]
        else:
            num = _digits(rng, 4)
            grp = [f"{prefix}{num}R{r}" for r in (1, 2, 3)]
        if any(s in taken for s in grp):
            continue
        taken.update(grp)
        groups.append(grp)
    return groups


def build_catalog(seed: int = 7) -> tuple[list[dict], dict[str, list[str]]]:
    rng = random.Random(seed)
    docs: list[dict] = []
    taken: set[str] = set()
    families: dict[str, list[str]] = {}  # family key -> doc ids

    # -- consumer lines (15 docs each) ---------------------------------------------------
    for si, (cat, noun, desc, _q) in enumerate(CONSUMER):
        key = f"C{si:02d}"
        for j in range(15):
            brand = rng.choice(RARE_BRANDS) if rng.random() < 0.6 else rng.choice(COMMON_BRANDS)
            abbr = "".join(c for c in brand.upper() if c.isalpha())[:3]
            while True:
                sku = f"{abbr}-{noun[:2].upper().replace(' ', 'X')}{_digits(rng, 4)}"
                if sku not in taken:
                    taken.add(sku)
                    break
            line = f"{rng.choice(LINES)} {rng.randint(2, 9)}"
            did = f"D{len(docs):05d}"
            docs.append({
                "doc_id": did, "sku": sku,
                "oem_codes": [],
                "brand": brand, "category": cat, "family": key, "noun": noun,
                "title": f"{brand} {noun.title()} {line}",
                "description": f"{desc} Available in {rng.choice(COLORS)}, {rng.randint(120, 2400)} g. "
                               f"Designed by {brand} in {rng.choice(COUNTRIES)}.",
            })
            families.setdefault(key, []).append(did)

    # -- industrial parts: 18 sibling groups x 3 revisions per family = 54 docs ------------
    for fi, (cat, noun, desc) in enumerate(INDUSTRIAL):
        key = f"I{fi:02d}"
        prefix = _rl(rng, 2) if fi % 6 in (1, 5) else _rl(rng, 3) if fi % 6 == 3 else _rl(rng, 1)
        groups = _industrial_bases(rng, fi % 6, prefix, taken, 18)
        for grp in groups:
            brand = rng.choice(RARE_BRANDS) if rng.random() < 0.5 else rng.choice(COMMON_BRANDS)
            group_oem = f"OEM-{_rl(rng, 2)}-{_digits(rng, 5)}"
            material = rng.choice(MATERIALS)
            for rev, sku in enumerate(grp, start=1):
                xref = f"{_rl(rng, 3)}{_digits(rng, 6)}"
                size = rng.choice([8, 10, 12, 16, 20, 25, 32, 40, 50, 63])
                rating = rng.choice([6, 10, 16, 25, 100, 250, 350])
                did = f"D{len(docs):05d}"
                docs.append({
                    "doc_id": did, "sku": sku, "oem_codes": [group_oem, xref],
                    "brand": brand, "category": cat, "family": key, "noun": noun,
                    "title": f"{brand} {noun.title()} {sku}",
                    "description": f"{desc} Material: {material}, nominal size {size} mm, rated {rating} bar. "
                                   f"Revision {rev}. Cross-reference {group_oem}; supersedes {xref}.",
                })
                families.setdefault(key, []).append(did)
    # -- showcase parts from the product brief (siblings act as hard negatives) ------------
    showcase = [
        ("S00", "hydraulics", "hydraulic seal kit", "Vexilon", "OEM-VX-40920", ["PRT-4092-A", "PRT-4092-B", "PRT-4092-C"]),
        ("S01", "motion", "servo motor", "Krova", "OEM-KR-90002", ["XJ900-REV1", "XJ900-REV2", "XJ900-REV3"]),
    ]
    for key, cat, noun, brand, oem, skus in showcase:
        desc = dict((n, d) for _c, n, d in INDUSTRIAL)[noun]
        for rev, sku in enumerate(skus, start=1):
            taken.add(sku)
            did = f"D{len(docs):05d}"
            xref = f"SHW{_digits(rng, 6)}"
            docs.append({"doc_id": did, "sku": sku, "oem_codes": [oem, xref], "brand": brand, "category": cat,
                         "family": key, "noun": noun, "title": f"{brand} {noun.title()} {sku}",
                         "description": f"{desc} Revision {rev}. Cross-reference {oem}; supersedes {xref}."})
            families.setdefault(key, []).append(did)
    return docs, families


def _jitter_sku(rng: random.Random, sku: str) -> tuple[str, str]:
    """Return (query, variant) - realistic ways users type a part number."""
    kind = rng.choice(["exact", "exact", "lower", "stripped", "stripped_lower", "spaced"])
    if kind == "exact":
        return sku, kind
    if kind == "lower":
        return sku.lower(), kind
    stripped = "".join(c for c in sku if c.isalnum())
    if kind == "stripped":
        return stripped, kind
    if kind == "stripped_lower":
        return stripped.lower(), kind
    return " ".join(sku.replace("/", "-").replace(".", "-").split("-")), kind


def build_queries(docs: list[dict], seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    by_id = {d["doc_id"]: d for d in docs}
    queries: list[dict] = []

    # exact_sku: SKU variants + unique OEM cross-reference codes
    industrial = [d for d in docs if d["oem_codes"]]
    consumer = [d for d in docs if not d["oem_codes"]]
    picks = rng.sample(industrial, 120) + rng.sample(consumer, 30)
    for d in picks:
        q, variant = _jitter_sku(rng, d["sku"])
        queries.append({"query": q, "slice": "exact_sku", "variant": variant, "relevant": {d["doc_id"]: 2}})
    for d in rng.sample(industrial, 40):
        queries.append({"query": d["oem_codes"][1], "slice": "exact_sku", "variant": "oem_xref",
                        "relevant": {d["doc_id"]: 2}})

    for sku in ("PRT-4092-B", "XJ900-REV2"):
        d = next(x for x in docs if x["sku"] == sku)
        queries.append({"query": sku, "slice": "exact_sku", "variant": "exact", "relevant": {d["doc_id"]: 2}})
        stripped = "".join(c for c in sku if c.isalnum())
        queries.append({"query": stripped, "slice": "exact_sku", "variant": "stripped", "relevant": {d["doc_id"]: 2}})

    # rare_brand: "<Brand> <noun>" -> docs of that brand in that product family
    pairs: dict[tuple[str, str], list[str]] = {}
    for d in docs:
        if d["brand"] in RARE_BRANDS:
            pairs.setdefault((d["brand"], d["family"]), []).append(d["doc_id"])
    cand = [(k, v) for k, v in pairs.items() if 1 <= len(v) <= 5]
    for (brand, fam), ids in rng.sample(cand, min(110, len(cand))):
        noun = by_id[ids[0]]["noun"]
        queries.append({"query": f"{brand} {noun}", "slice": "rare_brand", "variant": "brand_noun",
                        "relevant": {i: 2 for i in ids}})

    # semantic_intent: paraphrases that do not repeat the product nouns
    fam_ids: dict[str, list[str]] = {}
    for d in docs:
        fam_ids.setdefault(d["family"], []).append(d["doc_id"])
    for si, (_cat, _noun, _desc, qs) in enumerate(CONSUMER):
        for q in qs:
            queries.append({"query": q, "slice": "semantic_intent", "variant": "paraphrase",
                            "relevant": {i: 2 for i in fam_ids[f"C{si:02d}"]}})

    for i, q in enumerate(queries):
        q["qid"] = f"Q{i:04d}"
    return queries


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    docs, _ = build_catalog(a.seed)
    queries = build_queries(docs, a.seed + 4)
    out = Path(a.out_dir)
    write_jsonl(out / "catalog.jsonl", docs)
    write_jsonl(out / "queries.jsonl", queries)
    slices: dict[str, int] = {}
    for q in queries:
        slices[q["slice"]] = slices.get(q["slice"], 0) + 1
    print(f"wrote {len(docs)} docs, {len(queries)} queries {slices} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
