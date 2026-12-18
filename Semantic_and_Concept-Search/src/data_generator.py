"""Synthetic retail catalog (500 SKUs) + zero-keyword-overlap vocabulary-gap benchmark."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.logging_utils import log_event

CATEGORIES = ["Trail Running", "Road Running", "Hiking Boots",
              "Waterproof Outerwear", "Camping Gear", "Recovery Footwear"]

STOPWORDS = {"a", "an", "the", "for", "in", "on", "of", "to", "and", "or", "with", "that", "me",
             "my", "i", "is", "it", "at", "by", "from", "when", "while", "as", "into", "this", "are"}

TR, RR, HB, WO, CG, RF = CATEGORIES

# (category, brand, model, noun, terrain, waterproof, price, description, query, split)
_A = [
 # ---- Trail Running (eval)
 (TR, "Salomon", "Speedcross 6", "Trail Running Shoes", "soft ground", False, 139.95,
  "Aggressive multi-directional 5 mm Contagrip lugs and a Quicklace system for a locked-in fit on soft, loose surfaces. 10 mm drop, 300 g.",
  "footwear for muddy trails", "eval"),
 (TR, "Hoka", "Speedgoat 6", "Trail Running Shoes", "technical terrain", False, 155.0,
  "Max-cushion midsole with 5 mm Vibram Megagrip lugs for long, rocky descents. 4 mm drop, 292 g.",
  "cushioned kicks for ultra-distance mountain races", "eval"),
 (TR, "Altra", "Lone Peak 8", "Trail Running Shoes", "mixed terrain", False, 140.0,
  "Foot-shaped wide toe box with zero-drop platform, MaxTrac outsole and gaiter trap for debris protection.",
  "roomy toe-splay sneakers that keep pebbles out", "eval"),
 (TR, "La Sportiva", "Bushido III", "Trail Running Shoes", "technical terrain", False, 149.0,
  "Stiff TPU rock guard, precise last and sticky FriXion XT outsole for steep scrambles and technical ridgelines.",
  "grippy footwear for scrambling over sharp boulders", "eval"),
 (TR, "Brooks", "Cascadia 17 GTX", "Trail Running Shoes", "wet terrain", True, 169.95,
  "GORE-TEX membrane upper with TrailTack rubber and a ballistic rock shield for wet, rooty forest tracks.",
  "sneakers that keep socks dry when crossing creeks", "eval"),
 (TR, "Nike", "Pegasus Trail 5", "Trail Running Shoes", "light trail", False, 139.0,
  "Responsive React foam with moderate lugs, a bridge between pavement and gentle dirt paths. 9 mm drop.",
  "sneakers that handle both pavement and gravel paths on one outing", "eval"),
 (TR, "Saucony", "Peregrine 14", "Trail Running Shoes", "mixed terrain", False, 130.0,
  "PWRRUN cushioning, 4 mm PWRTRAC lugs, and a protective rock plate in a lightweight 270 g build.",
  "featherweight footwear for bounding down forest singletrack", "eval"),
 (TR, "On", "Cloudultra 2", "Trail Running Shoes", "ultra distance", False, 169.99,
  "CloudTec Phase cushioning with Missiongrip outsole and a protective rock plate for ultramarathon distances.",
  "plush footwear for all-day 100 km mountain events", "eval"),
 (TR, "Inov-8", "Mudclaw G 260", "Trail Running Shoes", "soft ground", False, 160.0,
  "8 mm deep graphene-enhanced studs, narrow precision fit and self-cleaning lug pattern for saturated turf.",
  "spiked kicks for cross-country races on churned-up wet fields", "eval"),
 (TR, "Merrell", "Moab Speed 2 GTX", "Trail Running Shoes", "wet terrain", True, 145.0,
  "Vibram TC5+ outsole with GORE-TEX liner and a breathable mesh collar for dependable all-weather outings.",
  "sneakers for splashing through puddles without soggy feet", "eval"),
 (TR, "Scarpa", "Spin Ultra", "Trail Running Shoes", "technical terrain", False, 159.0,
  "Wide-lugged Vibram Litebase outsole and EcoRide midsole tuned for fast, technical alpine ground.",
  "light alpine footwear for racing up craggy peaks", "eval"),
 (TR, "Topo Athletic", "Ultraventure 4", "Trail Running Shoes", "ultra distance", False, 150.0,
  "Anatomic wide toe box with Zipfoam stack and Vibram outsole built for multi-hour comfort.",
  "comfortable footwear for long days with swollen feet", "eval"),
 # ---- Road Running (eval)
 (RR, "Nike", "Vaporfly 3", "Road Running Shoes", "pavement racing", False, 259.99,
  "Carbon fiber plate with ZoomX foam delivering high energy return for marathon race day. 8 mm drop, 200 g.",
  "super-fast carbon footwear for a personal-best 42 km race", "eval"),
 (RR, "Brooks", "Ghost 16", "Road Running Shoes", "pavement daily", False, 139.95,
  "Soft DNA Loft v3 cushioning and a smooth heel-to-toe transition for everyday mileage.",
  "dependable everyday pair for easy daily miles", "eval"),
 (RR, "Asics", "Gel-Nimbus 26", "Road Running Shoes", "pavement daily", False, 159.99,
  "FF Blast Plus Eco foam and PureGEL heel cushioning for maximum plushness on long easy efforts.",
  "pillowy sneakers for sore joints on long easy efforts", "eval"),
 (RR, "Adidas", "Adizero Boston 12", "Road Running Shoes", "pavement tempo", False, 159.99,
  "Lightstrike Pro with ENERGYRODS 2.0 for fast tempo sessions and half-marathon pace.",
  "snappy sneakers for fast interval sessions at the track", "eval"),
 (RR, "Hoka", "Clifton 9", "Road Running Shoes", "pavement daily", False, 144.99,
  "Lightweight EVA foam with early-stage Meta-Rocker for smooth, cushioned daily training.",
  "soft rocker-sole footwear for beginners hitting the sidewalk", "eval"),
 (RR, "Saucony", "Endorphin Speed 4", "Road Running Shoes", "pavement tempo", False, 169.99,
  "Nylon plate sandwiched in PWRRUN PB foam, a versatile speed trainer for workouts and races.",
  "do-it-all speedy sneakers for hot summer tempo workouts", "eval"),
 (RR, "New Balance", "Fresh Foam 1080 v13", "Road Running Shoes", "pavement daily", False, 164.99,
  "Fresh Foam X midsole with engineered Hypoknit upper for plush, breathable comfort on hot asphalt.",
  "breathable sneakers for hot pavement", "eval"),
 (RR, "Mizuno", "Wave Rider 28", "Road Running Shoes", "pavement daily", False, 139.99,
  "Wave plate technology stabilizes the stride while Enerzy foam smooths landings.",
  "stable neutral footwear for tired legs on morning commutes", "eval"),
 (RR, "Puma", "Deviate Nitro 3", "Road Running Shoes", "pavement tempo", False, 159.99,
  "Nitro Elite foam with PWRPLATE for energetic toe-off in speed work and long runs.",
  "bouncy footwear that gives energy back on fast long efforts", "eval"),
 (RR, "Altra", "Torin 7", "Road Running Shoes", "pavement daily", False, 150.0,
  "Zero-drop platform, wide FootShape toe box and Altra EGO foam for natural-feeling daily mileage.",
  "natural-feel flat footwear that lets my toes splay", "eval"),
 (RR, "Skechers", "GOrun Razor 4", "Road Running Shoes", "pavement racing", False, 150.0,
  "Hyper Burst Pro foam in a flat, minimal profile built for short fast road racing.",
  "lightweight kicks for sprinting a 5 km fun race", "eval"),
 (RR, "Karhu", "Ikoni 3.0", "Road Running Shoes", "pavement daily", False, 140.0,
  "Fulcrum Ride technology and breathable engineered knit upper for confident forefoot strike.",
  "supportive sneakers for overpronators who log weekly mileage", "eval"),
 # ---- Hiking Boots (eval)
 (HB, "Salomon", "Quest 4 GTX", "Hiking Boots", "backcountry", True, 230.0,
  "GORE-TEX waterproof leather-textile upper with Advanced Chassis for heavy loads on rugged multi-day routes.",
  "sturdy ankle-high footwear for carrying a heavy load over several days", "eval"),
 (HB, "Merrell", "Moab 3 Mid WP", "Hiking Boots", "day hike", True, 140.0,
  "Out-of-the-box comfort with Vibram TC5+ outsole and M Select Dry membrane for weekend outings.",
  "comfy-from-day-one footwear for casual weekend ramblings", "eval"),
 (HB, "Lowa", "Renegade GTX Mid", "Hiking Boots", "mixed terrain", True, 259.95,
  "Nubuck leather upper with GORE-TEX Performance Comfort lining and Monowrap midsole for durable all-round trekking.",
  "durable lifetime footwear for hauling gear up mountains", "eval"),
 (HB, "Scarpa", "Zodiac Plus GTX", "Hiking Boots", "alpine", True, 279.0,
  "Stiff midsole and crampon-compatible welt for alpine approaches and scrambling on rock and snow.",
  "rigid footwear for icy summit approaches that fit crampons", "eval"),
 (HB, "Oboz", "Bridger Mid BDry", "Hiking Boots", "day hike", True, 200.0,
  "Waterproof B-DRY membrane, Sawtooth outsole and a supportive insole that cradles the arch.",
  "foot-cradling support for aching arches on weekend treks", "eval"),
 (HB, "Keen", "Targhee IV Mid WP", "Hiking Boots", "day hike", True, 165.0,
  "Wide toe box and KEEN.DRY membrane with a reliable rubber outsole for soggy paths.",
  "roomy-toed footwear for wide feet on damp paths", "eval"),
 (HB, "Danner", "Mountain 600", "Hiking Boots", "mixed terrain", True, 220.0,
  "Full-grain leather, Vibram outsole and recraftable construction with a retro look.",
  "classic repairable leather footwear that looks good at the pub afterwards", "eval"),
 (HB, "Columbia", "Newton Ridge Plus", "Hiking Boots", "day hike", True, 100.0,
  "Budget-friendly waterproof leather boot with Techlite midsole for light trail days.",
  "inexpensive waterproof footwear for occasional strolls", "eval"),
 (HB, "Altra", "Lone Peak Hiker 2", "Hiking Boots", "backcountry", False, 170.0,
  "Zero-drop, foot-shaped design with a rugged Vibram MegaGrip sole built for natural-feeling backpacking.",
  "flat-soled lightweight footwear for thru-walkers who hate stiff soles", "eval"),
 (HB, "La Sportiva", "Nepal Cube GTX", "Hiking Boots", "alpine", True, 449.0,
  "Insulated, fully rigid mountaineering build for glacier travel and technical ice with step-in crampon compatibility.",
  "frostbite-proof heavyweight footwear for glacier expeditions", "eval"),
 # ---- Waterproof Outerwear (eval)
 (WO, "Arc'teryx", "Beta AR", "GORE-TEX Shell", "alpine", True, 600.0,
  "Three-layer GORE-TEX PRO membrane with helmet-compatible StormHood for all-round alpine protection.",
  "jacket that keeps me dry in a downpour", "eval"),
 (WO, "Patagonia", "Torrentshell 3L", "Rain Jacket", "everyday", True, 179.0,
  "Recycled nylon three-layer H2No Performance Standard shell with pit zips, a packable everyday storm layer.",
  "affordable layer for drizzle on the daily commute", "eval"),
 (WO, "Outdoor Research", "Helium Rain", "Ultralight Jacket", "ultralight", True, 159.0,
  "Pertex Shield 2.5-layer, 6.4 oz, packs into its own pocket for weight-conscious backpackers.",
  "feather-light storm protection that stuffs into a fist-sized pouch", "eval"),
 (WO, "The North Face", "Venture 2", "Rain Jacket", "everyday", True, 99.0,
  "DryVent two-layer shell with fully taped seams and adjustable hood.",
  "budget coat to stay dry on rainy dog walks", "eval"),
 (WO, "Rab", "Kangri GTX", "Hardshell", "alpine", True, 450.0,
  "Lightweight GORE-TEX Active fabric, minimal weight, for fast-and-light mountain days.",
  "light coat for blistering mountain days when sleet hits", "eval"),
 (WO, "Marmot", "Minimalist GORE-TEX", "Rain Jacket", "everyday", True, 225.0,
  "Paclite GORE-TEX membrane with Angel Wing Movement for all-day comfort in wet weather.",
  "stormproof outer layer for a damp city walking holiday", "eval"),
 (WO, "Mountain Hardwear", "Stretch Ozonic", "Rain Jacket", "everyday", True, 175.0,
  "Stretchy 2.5-layer Dry.Q membrane for mobility, great for scrambling in showers.",
  "elastic storm layer that doesn't restrict arm swing while climbing", "eval"),
 (WO, "Fjallraven", "Keb Eco-Shell", "Hardshell", "arctic", True, 550.0,
  "Durable recycled eco-shell with large pit vents and a roomy fit for cold, wet expeditions.",
  "roomy coat for subarctic trips with room for layers", "eval"),
 (WO, "Columbia", "Watertight II", "Rain Jacket", "everyday", True, 80.0,
  "Omni-Tech waterproof-breathable nylon with a packable hood and sealed seams at a budget price.",
  "cheap emergency cover to toss in a daypack", "eval"),
 (WO, "Arc'teryx", "Atom Hoody", "Insulated Parka", "cold", False, 299.0,
  "Coreloft synthetic insulation with air-permeable side panels, a breathable midlayer for cold-weather exertion.",
  "warm breathable midlayer to wear while skinning uphill in winter", "eval"),
 # ---- Camping Gear (eval)
 (CG, "Osprey", "Exos 48", "Backpack", "ultralight", False, 260.0,
  "Ultralight 48 L framed pack with AirSpeed suspended mesh back panel, 1.2 kg.",
  "ultralight pack for weekend trek", "eval"),
 (CG, "Big Agnes", "Copper Spur HV UL2", "Tent", "backpacking", True, 549.95,
  "Two-person freestanding shelter with 3 lb 1 oz trail weight, two doors and two vestibules.",
  "tiny two-person shelter that weighs next to nothing", "eval"),
 (CG, "Therm-a-Rest", "NeoAir XLite NXT", "Sleeping Pad", "backpacking", False, 219.95,
  "R-value 4.5 inflatable mat weighing 12 oz with a packed size of a water bottle.",
  "inflatable mat for cold nights that squashes small", "eval"),
 (CG, "Jetboil", "Flash", "Camp Stove", "backpacking", False, 119.95,
  "Integrated cooking system that boils 0.5 L in 100 seconds with push-button igniter.",
  "gadget that brews coffee in under two minutes at the summit", "eval"),
 (CG, "Katadyn", "BeFree 1.0L", "Water Filter", "backpacking", False, 49.95,
  "0.1 micron hollow-fiber filter, 2 L/min flow rate, collapsible flask.",
  "gear for drinking safely from streams", "eval"),
 (CG, "Black Diamond", "Distance Carbon Z", "Trekking Poles", "alpine", False, 189.95,
  "Z-fold carbon shafts with FlickLock adjustment weigh 9.6 oz per pair.",
  "foldable sticks to take weight off knees on steep descents", "eval"),
 (CG, "Petzl", "Actik Core", "Headlamp", "night", False, 79.95,
  "450 lumen rechargeable beam with red night-vision mode and a lightweight headband.",
  "illumination for finding the latrine at 3 a.m. in the wilderness", "eval"),
 (CG, "Sea to Summit", "Spark SP II", "Sleeping Bag", "backpacking", False, 479.0,
  "850+ loft goose down, 30 F comfort rating, 1 lb 2 oz, compresses to a loaf size.",
  "feathery quilted cocoon for slumbering outdoors in near-freezing overnights", "eval"),
 (CG, "Nemo", "Dagger OSMO 2P", "Tent", "backpacking", True, 429.95,
  "Pole-supported two-person shelter with OSMO fly fabric that resists sag in wet, windy conditions.",
  "rainproof lodging for two people riding out a coastal storm", "eval"),
 (CG, "Garmin", "inReach Mini 2", "Satellite Communicator", "remote", False, 399.99,
  "Two-way messaging and SOS via the Iridium network with 14-day battery in a 100 g unit.",
  "emergency gadget for calling for help in zero-cell-service wilderness", "eval"),
 (CG, "Hennessy", "Hex Rainfly", "Hammock", "forest", True, 189.0,
  "Asymmetric-ridge suspension with integrated bug net and rain cover for camping between trees.",
  "tree-slung bed for sleeping off the ground in bug season", "eval"),
 # ---- Recovery Footwear (eval)
 (RF, "Hoka", "Ora Recovery Slide 3", "Slides", "post-run", False, 59.99,
  "Dual-density EVA with a rockered sole to relieve plantar pressure post-workout.",
  "cushy pool-deck footwear for tired feet after a marathon", "eval"),
 (RF, "Oofos", "OOriginal", "Sandals", "post-run", False, 59.95,
  "OOfoam absorbs 37 percent more impact than traditional foam; arch support for recovery.",
  "shock-absorbing flip-flops after leg day", "eval"),
 (RF, "Crocs", "Classic Lined", "Clogs", "casual", False, 69.99,
  "Fleece-lined Croslite clog for warm, lightweight comfort around the house.",
  "cozy warm footwear for padding around on chilly mornings", "eval"),
 (RF, "Brooks", "Revel 6", "Slides", "post-run", False, 45.0,
  "Soft BioMoGo DNA foam footbed with contoured arch for slipping on after a long effort.",
  "slip-on pair for gym lockers and sore soles", "eval"),
 (RF, "Teva", "Hurricane XLT2", "Sandals", "water", True, 60.0,
  "Quick-drying webbing straps and a durable rubber outsole, a classic amphibious pair.",
  "open footwear for kayaking and river wading", "eval"),
 (RF, "Birkenstock", "Arizona EVA", "Sandals", "casual", True, 54.95,
  "Lightweight molded EVA with contoured footbed and adjustable straps, fully waterproof.",
  "washable beach flip-offs for the shower and the lake", "val"),
 (RF, "Adidas", "Adilette Cloudfoam", "Slides", "post-run", False, 35.0,
  "Cloudfoam footbed for step-in comfort and a quick-dry strap.",
  "inexpensive footwear to swap into after swim practice", "val"),
 (RF, "Hoka", "Ora Luxe", "Clogs", "post-run", False, 109.99,
  "Plush recovery clog with heel strap and a rocker geometry for walking off sore tendons.",
  "enclosed squishy shoes for sore achilles after a long race", "val"),
 (RF, "Vionic", "Relax Recovery", "Slides", "casual", False, 49.99,
  "Orthotic arch support with a deep heel cup to alleviate foot fatigue.",
  "orthotic comfort for people on their feet all day at work", "val"),
 (RF, "Nike", "Victori One", "Slides", "post-run", False, 24.99,
  "Soft foam footbed with a swoosh strap, durable and quick to dry after showers.",
  "bargain pair for the locker room", "val"),
 # ---- validation anchors (held out for trainer validation MRR; different phrasing)
 (TR, "Altra", "Timp 5", "Trail Running Shoes", "mixed terrain", False, 150.0,
  "Zero-drop Altra EGO MAX cushioning with a rock plate and Vibram MegaGrip outsole for technical mountain terrain.",
  "balanced zero-drop footwear for rocky ridgelines", "val"),
 (RR, "On", "Cloudmonster 2", "Road Running Shoes", "pavement daily", False, 169.99,
  "Oversized CloudTec Phase pods with Helion superfoam deliver a bouncy, high-stack feel.",
  "bouncy chunky-soled sneakers for easy asphalt days", "val"),
 (HB, "Timberland", "White Ledge Mid", "Hiking Boots", "day hike", True, 140.0,
  "Seam-sealed waterproof leather with padded collar and rugged lugged outsole.",
  "leather ankle-wrapping footwear for rainy autumn strolls", "val"),
 (WO, "Helly Hansen", "Seven J", "Rain Jacket", "everyday", True, 130.0,
  "Helly Tech Protection 2-layer shell with storm hood, packable for city rain.",
  "light coat for splashy metropolitan commuting", "val"),
 (CG, "MSR", "PocketRocket 2", "Camp Stove", "backpacking", False, 49.95,
  "Ultralight 2.6 oz canister stove that boils a liter of water in 3.5 minutes.",
  "tiny burner for heating soup at the basecamp", "val"),
 (RF, "Hoka", "Ora Primo", "Slides", "post-run", False, 79.99,
  "Meta-Rocker geometry with a soft EVA footbed designed to ease transition after hard efforts.",
  "squishy rocking footwear to unwind after interval sessions", "val"),
 (TR, "Hoka", "Tecton X 3", "Trail Running Shoes", "technical terrain", False, 200.0,
  "Dual carbon plates with Vibram Megagrip lugs for fast, technical mountain racing.",
  "carbon-plated footwear for racing over steep rugged climbs", "val"),
 (RR, "Brooks", "Hyperion Max 2", "Road Running Shoes", "pavement racing", False, 179.95,
  "DNA Gold foam with a lightweight plate for fast workouts and race day.",
  "fast-feeling footwear for hard morning workouts", "val"),
 (HB, "Zamberlan", "Vioz GTX", "Hiking Boots", "backcountry", True, 349.0,
  "Full-grain waterproof leather mid-weight boot built for rugged mountain traverses.",
  "stiff dependable footwear for long alpine traverses", "val"),
 (WO, "Black Diamond", "StormLine Stretch", "Rain Jacket", "everyday", True, 149.0,
  "Stretchy 2.5-layer BD.dry fabric with pit vents for climbing in drizzle.",
  "elastic wet-weather layer for cragging after a shower", "val"),
 (CG, "Nalgene", "Wide Mouth 1L", "Water Bottle", "everyday", False, 22.0,
  "BPA-free Tritan copolyester bottle with leak-proof cap and wide opening.",
  "sturdy drinking vessel for the daypack", "val"),
 (RF, "Oofos", "OOahh Sport", "Slides", "post-run", False, 54.95,
  "Contoured OOfoam sport slide with a soft padded strap.",
  "cushioned athletic pair for calf soreness after tempo days", "val"),
 (CG, "Kelty", "Cosmic 20", "Sleeping Bag", "backpacking", False, 119.0,
  "DriDown insulation with a mummy cut, compressible, rated to 20 F.",
  "snug nighttime cocoon for early-spring trips below freezing", "val"),
 (WO, "Marmot", "PreCip Eco", "Rain Jacket", "everyday", True, 100.0,
  "Recycled NanoPro membrane, pit zips, packable with a stuff-in-pocket design.",
  "thin raincoat for stowing in a day bag", "val"),
 (HB, "Vasque", "Breeze AT Mid GTX", "Hiking Boots", "day hike", True, 170.0,
  "GORE-TEX lined breathable mid with grippy Vibram outsole and flexible chassis.",
  "breathable damp-proof footwear for warm summer climbs", "val"),
 (TR, "Salomon", "Sense Ride 5", "Trail Running Shoes", "mixed terrain", False, 130.0,
  "Quicklace, ample cushioning and Contagrip lugs for a versatile all-rounder.",
  "easy do-everything pair for newbies hitting the dirt", "val"),
 (RR, "Hoka", "Mach 6", "Road Running Shoes", "pavement tempo", False, 139.99,
  "Lightweight, responsive, with a stable geometry for fast daily training.",
  "perky lightweight pair for fast training in the sun", "val"),
 (CG, "Coleman", "Sundome 4", "Tent", "car camping", True, 120.0,
  "Four-person dome with WeatherTec system and easy setup for family camping near the car.",
  "easy family lodging for weekend drives to a lake", "val"),
 (RF, "Crocs", "Echo Clog", "Clogs", "casual", False, 59.99,
  "Lightweight clog with a roomy fit and ventilation ports.",
  "ventilated casual pair for lounging at a campground", "val"),
 (WO, "Patagonia", "Triolet", "Hardshell", "alpine", True, 399.0,
  "Three-layer GORE-TEX with a stowable hood and pit zips for backcountry ski days.",
  "burly storm armour for backcountry ski tours", "val"),
]

# Filler generators per category -------------------------------------------------
_F = {
 TR: dict(brands=["Salomon", "Hoka", "Altra", "Brooks", "Saucony", "Nike", "La Sportiva", "Merrell", "Scott", "Mammut"],
          models=["Ridge", "Summit", "Peak", "Ascent", "Rapid", "Vector", "Crest", "Trailblaze", "Glacier", "Mesa", "Ultra Flow"],
          noun=["Trail Running Shoes"], terrain=["mixed terrain", "technical terrain", "soft ground", "light trail"],
          wp=0.25, price=(100, 190),
          feats=["lugged rubber outsole for traction", "responsive foam midsole", "protective toe bumper", "breathable engineered mesh upper",
                 "lightweight rock plate", "secure lace system", "durable ripstop upper", "cushioned heel for descents"]),
 RR: dict(brands=["Nike", "Brooks", "Asics", "Adidas", "New Balance", "Mizuno", "Saucony", "Hoka", "Puma", "Reebok"],
          models=["Stride", "Velocity", "Pulse", "Glide", "Tempo", "Surge", "Sprint", "Cruise", "Aero", "Dash", "Pace"],
          noun=["Road Running Shoes"], terrain=["pavement daily", "pavement tempo", "pavement racing"],
          wp=0.0, price=(90, 200),
          feats=["lightweight foam midsole", "engineered knit upper", "smooth heel-to-toe transition", "durable carbon rubber outsole",
                 "responsive energy return", "padded collar", "breathable mesh", "neutral support platform"]),
 HB: dict(brands=["Salomon", "Merrell", "Lowa", "Scarpa", "Keen", "Oboz", "Danner", "Columbia", "Vasque", "Zamberlan"],
          models=["Ranger", "Pathfinder", "Ridgeline", "Summit", "Guide", "Alpine", "Trekker", "Highland", "Rover", "Timber"],
          noun=["Hiking Boots"], terrain=["day hike", "backcountry", "mixed terrain", "alpine"],
          wp=0.7, price=(110, 330),
          feats=["leather and textile upper", "rugged Vibram outsole", "supportive ankle collar", "cushioned EVA midsole",
                 "protective rubber toe cap", "gusseted tongue to keep debris out", "stable torsion shank", "removable contoured footbed"]),
 WO: dict(brands=["Arc'teryx", "Patagonia", "The North Face", "Outdoor Research", "Marmot", "Rab", "Columbia", "Mountain Hardwear", "Helly Hansen", "Berghaus"],
          models=["Storm", "Cascade", "Alpha", "Zenith", "Nimbus", "Squall", "Tempest", "Alder", "Horizon", "Boreal", "Mistral"],
          noun=["Rain Jacket", "Hardshell Jacket", "GORE-TEX Shell", "Waterproof Parka"], terrain=["everyday", "alpine", "cold", "ultralight"],
          wp=1.0, price=(90, 620),
          feats=["fully taped seams", "adjustable storm hood", "pit zips for ventilation", "DWR-treated face fabric",
                 "packable into its own pocket", "waterproof-breathable membrane", "articulated sleeves", "water-resistant zippers"]),
 CG: dict(brands=["Osprey", "Big Agnes", "Therm-a-Rest", "MSR", "Black Diamond", "Petzl", "Sea to Summit", "Nemo", "Kelty", "REI Co-op"],
          models=["Basecamp", "Ridge", "Voyager", "Trailhead", "Nomad", "Tundra", "Alpine", "Pioneer", "Meadow", "Ember"],
          noun=["Backpack", "Tent", "Sleeping Bag", "Camp Stove", "Headlamp", "Trekking Poles", "Sleeping Pad", "Water Filter"],
          terrain=["backpacking", "car camping", "alpine", "forest"],
          wp=0.2, price=(25, 520),
          feats=["lightweight packable design", "durable ripstop fabric", "easy setup", "compact packed size",
                 "weather-resistant construction", "reinforced stress points", "adjustable fit", "field-repairable parts"]),
 RF: dict(brands=["Hoka", "Oofos", "Crocs", "Brooks", "Teva", "Birkenstock", "Adidas", "Vionic", "Nike", "Under Armour"],
          models=["Ora", "Revive", "Restore", "Unwind", "Loft", "Cloud", "Relax", "Glide", "Plush", "Soothe"],
          noun=["Slides", "Sandals", "Clogs"], terrain=["post-run", "casual", "water"],
          wp=0.3, price=(20, 120),
          feats=["soft foam footbed", "contoured arch support", "quick-dry upper", "non-slip outsole",
                 "lightweight construction", "easy slip-on design", "cushioned heel", "rocker geometry"]),
}


def _tok(s: str) -> set[str]:
    out = set()
    for t in re.findall(r"[a-z0-9']+", s.lower()):
        t = t.replace("'", "")
        if t in STOPWORDS:
            continue
        out.add(t)
    return out


def lexical_overlap(query: str, title: str) -> set[str]:
    return _tok(query) & _tok(title)


def _specs(cat: str, rng: random.Random) -> str:
    if cat in (TR, RR, HB, RF):
        return (f"Weight: {rng.randint(180, 520)} g | Drop: {rng.choice([0, 4, 6, 8, 10, 12])} mm | "
                f"Stack: {rng.randint(18, 42)} mm | Upper: {rng.choice(['mesh', 'knit', 'leather', 'ripstop'])}")
    if cat == WO:
        return (f"Weight: {rng.randint(180, 520)} g | Membrane: {rng.choice(['GORE-TEX', '2.5-layer', '3-layer', 'DryVent'])} | "
                f"Hydrostatic head: {rng.choice([10, 15, 20, 28])}k mm")
    return f"Weight: {rng.randint(60, 2400)} g | Packed size: {rng.randint(5, 45)} L | Season: {rng.choice(['3-season', '4-season', 'summer'])}"


def generate(n_products: int | None = None, seed: int | None = None) -> dict:
    s = get_settings()
    n = n_products or s.n_products
    rng = random.Random(seed if seed is not None else s.seed)
    rows, titles = [], set()

    def add(cat, brand, model, noun, terrain, wp, price, desc):
        title = f"{brand} {model} {noun}"
        if title in titles:
            return None
        titles.add(title)
        row = dict(title=title, brand=brand, category=cat, price=round(price, 2),
                   in_stock=rng.random() > 0.15, waterproof=bool(wp), terrain=terrain,
                   description=desc, technical_specs=_specs(cat, rng))
        rows.append(row)
        return row

    anchors = []
    for (cat, brand, model, noun, terrain, wp, price, desc, q, split) in _A:
        row = add(cat, brand, model, noun, terrain, wp, price, desc)
        row["in_stock"] = True  # benchmark targets are always buyable
        anchors.append((row, q, split))

    counts = {c: sum(1 for r in rows if r["category"] == c) for c in CATEGORIES}
    target = max(n // len(CATEGORIES), 1)
    for cat in CATEGORIES:
        f = _F[cat]
        guard = 0
        while counts[cat] < target and guard < 5000:
            guard += 1
            brand, model = rng.choice(f["brands"]), rng.choice(f["models"])
            ver = rng.choice(["", f" {rng.randint(2, 15)}", f" {rng.choice(['II', 'III', 'Pro', 'Lite', 'Plus', 'Elite'])}"])
            noun = rng.choice(f["noun"])
            wp = rng.random() < f["wp"]
            feats = rng.sample(f["feats"], 3)
            desc = f"{feats[0].capitalize()}, {feats[1]} and {feats[2]}."
            if add(cat, brand, model + ver, noun, rng.choice(f["terrain"]), wp,
                   rng.uniform(*f["price"]), desc):
                counts[cat] += 1
    guard = 0
    while len(rows) < n and guard < 5000:
        guard += 1
        cat = rng.choice(CATEGORIES)
        f = _F[cat]
        add(cat, rng.choice(f["brands"]), rng.choice(f["models"]) + f" {rng.randint(2, 40)}", rng.choice(f["noun"]),
            rng.choice(f["terrain"]), rng.random() < f["wp"], rng.uniform(*f["price"]),
            ", ".join(rng.sample(f["feats"], 2)).capitalize() + ".")

    rng.shuffle(rows)
    ordered = []
    for i, r in enumerate(rows):
        r["sku"] = f"SKU-{i + 1:04d}"
        ordered.append({"sku": r["sku"], **{k: v for k, v in r.items() if k != "sku"}})

    eval_q, val_q = [], []
    for row, q, split in anchors:
        ov = lexical_overlap(q, row["title"])
        if ov:
            raise ValueError(f"Query '{q}' overlaps title '{row['title']}': {ov}")
        bucket = eval_q if split == "eval" else val_q
        bucket.append(dict(qid=f"{split[0]}{len(bucket) + 1:03d}", query=q, target_sku=row["sku"],
                           target_title=row["title"], category=row["category"]))

    for path, data in ((s.raw_dir / "catalog.jsonl", ordered),
                       (s.eval_dir / "gap_queries.jsonl", eval_q),
                       (s.eval_dir / "val_queries.jsonl", val_q)):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log_event("data_generation", products=len(ordered), eval_queries=len(eval_q), val_queries=len(val_q),
              categories={c: sum(1 for r in ordered if r["category"] == c) for c in CATEGORIES})
    return {"catalog": ordered, "eval_queries": eval_q, "val_queries": val_q}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_catalog(enriched: bool = False) -> list[dict]:
    s = get_settings()
    p = s.enriched_dir / "catalog_enriched.jsonl" if enriched else s.raw_dir / "catalog.jsonl"
    return load_jsonl(p)


def load_eval_queries() -> list[dict]:
    return load_jsonl(get_settings().eval_dir / "gap_queries.jsonl")


def load_val_queries() -> list[dict]:
    return load_jsonl(get_settings().eval_dir / "val_queries.jsonl")


if __name__ == "__main__":
    out = generate()
    print(len(out["catalog"]), "products;", len(out["eval_queries"]), "eval queries;", len(out["val_queries"]), "val queries")
