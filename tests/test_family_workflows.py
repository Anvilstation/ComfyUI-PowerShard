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
        assert all(t in FAMILY_NODES or t == "PowerShardConfig" for t in types if t.startswith("PowerShard"))
    if "seedvr2" in path.name:
        assert {"PowerShardConfig", "PowerShardSeedVR2Model", "PowerShardSeedVR2VAE", "PowerShardSeedVR2Encode",
                "PowerShardSeedVR2Decode", "SeedVR2Conditioning", "SeedVR2PostProcessing"} <= types
        graph, = workflow["definitions"]["subgraphs"]
        by_id = {node["id"]: node for node in graph["nodes"]}
        consumers = [by_id[e["target_id"]]["type"] for e in graph["links"] if e["type"] == "POWERSHARD_CONFIG"]
        assert sorted(consumers) == ["PowerShardSeedVR2Model", "PowerShardSeedVR2VAE"]
        return
    assert "PowerShardFamilyEncoder" in types
    if "pika" in path.name:
        assert {"PowerShardPikaBase", "PowerShardPikaFlexLoader", "PowerShardPikaSigmas"} <= types
        assert "LoraLoaderModelOnly" not in types
    elif "pi-H3" in path.name:
        assert {"Load LakonLab Adapter", "pi-Flow Scheduler", "PowerShardNativeH3Attention"} <= types
        assert ("DWD Decode" in types) == ("DWD" in path.name)
    elif "2k_ic" in path.name:
        assert {"OpenH3ICDraft", "OpenH3ICComposeLatent", "OpenH3ICSigmas", "MiniMaxH3ReferenceToVideo",
                "PowerShardConfig", "PowerShardNativeH3Attention"} <= types
        nodes = {n["id"]: n for n in workflow["nodes"]}
        edges = {(nodes[a]["type"], nodes[b]["type"], nodes[b]["inputs"][j]["name"])
                 for _, a, _, b, j, _ in workflow["links"]}
        assert ("OpenH3ICDraft", "MiniMaxH3ReferenceToVideo", "ref_videos.ref_video_0") in edges
        assert ("OpenH3ICDraft", "CreateVideo", "audio") in edges
        assert ("PowerShardNativeH3Attention", "BasicGuider", "model") in edges
        assert ("PowerShardConfig", "PowerShardFamilyEncoder", "config") in edges
        assert ("PowerShardConfig", "PowerShardNativeH3Attention", "config") in edges
    elif "regenerate" in path.name:
        assert {"OpenH3RegenLora", "OpenH3RegenUpscale", "OpenH3RegenSigmas", "PowerShardNativeH3Attention"} <= types
    else:
        assert "PowerShardFamilyImageLoader" in types
        assert "SaveImage" in types


class FamilyWorkflows(unittest.TestCase):
    def test_graphs(self):
        workflows = sorted(WORKFLOWS.glob("*.json"))
        self.assertEqual(len(workflows), 16)
        for path in workflows:
            with self.subTest(workflow=path.name):
                check_family_workflow(path)

    def test_pika_partition_names(self):
        self.assertEqual(_pika_partition(r"ref2va\pika_h3_flex_fl2va_v1.safetensors"), "fl2va")
        self.assertEqual(_pika_partition("adapters/pika_ref2va.safetensors"), "ref2va")
        self.assertIsNone(_pika_partition("custom.safetensors"))
