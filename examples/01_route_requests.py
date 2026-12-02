"""Route plain-language requests with the offline router of pyCSAMT 2.6.5.

No language model, network or data is needed. Each request receives one of
seven intents; executable ones also receive a registry workflow.

    python examples/01_route_requests.py
"""
from pycsamt.agents._workflows import classify_workflow, normalise_workflow
from pycsamt.agents.router import classify_intent_offline

ACTIONABLE = {"workflow", "code", "plot"}
REQUESTS = [
    "Plot the phase tensor ellipses of line L22",
    "Rotate the impedance tensors of line L26 to 52.5 degrees",
    "Write a Python script that reads the EDI files of L26 and plots "
    "apparent resistivity",
    "What does the AMA filter do?",
    "Count how many stations of the imported line have missing coordinates",
]

for text in REQUESTS:
    intent, confidence = classify_intent_offline(text)[:2]
    workflow = classify_workflow(text) if intent in ACTIONABLE else None
    workflow = normalise_workflow(workflow) if workflow else "-"
    print(f"{intent:9s} {confidence:4.2f}  {workflow:12s}  {text[:58]}")
