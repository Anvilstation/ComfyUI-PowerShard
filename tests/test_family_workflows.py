import json
from pathlib import Path

import unittest

from powershard.model_family_nodes import FAMILY_NODES, _pika_partition


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / "example_workflows" / "families"


def check_family_workflow(path):
    workflow = json.loads(path.read_text(encoding="utf-8"))
    types = set()
    for graph in [workflow, *workflow.get("definitions", {}).get("subgraphs", [])]:
        nodes = {node["id"]: node for node in graph["nodes"]}
        types.update(node["type"] for node in nodes.values())
        for link in graph["links"]:
            if isinstance(link, dict):
                link = [link[k] for k in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")]
            edge, source, out_idx, target, in_idx, kind = link
            if source in nodes:
                out = nodes[source]["outputs"][out_idx]
                assert edge in (out["links"] or [])
                if nodes[source]["type"] in FAMILY_NODES:
                    assert out["type"] == kind
            if target in nodes:
                incoming = nodes[target]["inputs"][in_idx]
                assert incoming["link"] == edge
                if nodes[target]["type"] in FAMILY_NODES:
                    assert incoming["type"] == kind
        assert all(t in FAMILY_NODES for t in types if t.startswith("PowerShard"))
    assert "PowerShardFamilyEncoder" in types
    if "pika" in path.name:
        assert {"PowerShardPikaBase", "PowerShardPikaFlexLoader", "PowerShardPikaSigmas"} <= types
        assert "LoraLoaderModelOnly" not in types
    elif "pi-H3" in path.name:
        assert {"Load LakonLab Adapter", "pi-Flow Scheduler", "PowerShardNativeH3Attention"} <= types
        assert ("DWD Decode" in types) == ("DWD" in path.name)
    elif "regenerate" in path.name:
        assert {"OpenH3RegenLora", "OpenH3RegenUpscale", "OpenH3RegenSigmas", "PowerShardNativeH3Attention"} <= types
    else:
        assert "PowerShardFamilyImageLoader" in types
        assert "SaveImage" in types


class FamilyWorkflows(unittest.TestCase):
    def test_graphs(self):
        workflows = sorted(WORKFLOWS.glob("*.json"))
        self.assertEqual(len(workflows), 13)
        for path in workflows:
            with self.subTest(workflow=path.name):
                check_family_workflow(path)

    def test_pika_partition_names(self):
        self.assertEqual(_pika_partition(r"ref2va\pika_h3_flex_fl2va_v1.safetensors"), "fl2va")
        self.assertEqual(_pika_partition("adapters/pika_ref2va.safetensors"), "ref2va")
        self.assertIsNone(_pika_partition("custom.safetensors"))
