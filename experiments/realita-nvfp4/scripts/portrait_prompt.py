"""Local prompt for the white blouse portrait. Leave upstream examples intact."""
import hashlib
from pathlib import Path

PORTRAIT_SHA = 'eb95ddeeb06631500402df10ac28d4fb29c7df7899ed723af4c4a7f3c76565fd'

GLOBAL = """subject_definitions:
<Picture 1> is the visual reference for [Shot 1]. Preserve its vertical composition, the woman's identity and the soft daylight from the window.
<Subject 1> is the woman in <Picture 1>. She has long dark hair, a white short-sleeved blouse with delicate trim, and a fine pendant necklace. She is seated beside a wooden counter.
<Audio 1> provides the speaking voice and natural cadence of <Subject 1> (S1).

summary:
[reference generation + audio reference] In a single vertical portrait shot, <Subject 1> speaks directly to the camera beside a sunlit window.

retention_analysis:
<Picture 1> (shot-planning reference for [Shot 1]): preserve the framing, camera angle, background and direction of the daylight.
<Subject 1> (appears in [Shot 1]): preserve her facial features, hair, clothing and seated posture.
<Audio 1>: use the vocal timbre for the new dialogue.

detailed_description:
[Shot 1] Static Shot. <Subject 1> sits slightly turned toward the window with her face turned toward the camera. Soft light falls across her face. A table lamp and a small framed botanical print sit to the left, with leafy trees visible through the glass. Her eyes and lips stay in focus as she speaks. The camera remains still.

overall_soundscape:
Clear conversational speech in a quiet room.

non_diegetic_music:
N/A"""

MOTION = """[Shot 1] Static Shot. <Subject 1> looks into the lens with a relaxed smile. She speaks clearly, blinking naturally, with a slight nod at the end of the sentence. Her hands stay still and her face remains unobstructed. <Subject 1> (S1) speaks in a mid-high-pitched voice matching <Audio 1>: <d>[Polish] Świeży bukiet potrzebuje czystej wody każdego dnia.</d>"""


def prompts(example, image, preset='auto'):
    if preset == 'auto':
        preset = 'portrait' if hashlib.sha256(Path(image).read_bytes()).hexdigest() == PORTRAIT_SHA else 'example'
    if preset == 'portrait':
        return GLOBAL, MOTION
    return example['global_text'], example['segments'][0]['motion_text']
