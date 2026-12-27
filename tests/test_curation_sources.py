import json
import unittest
from unittest.mock import Mock

from domain_types import ChatHistoryEntry
from memory import _memory_metadata
from memory_curator import MAX_CURATION_CHUNK_MESSAGES, MemoryCurator, _resolve_refs


class SourceTest(unittest.TestCase):
    def test_malformed_references(self):
        for value in (None, "1", [], [True], [1.0], [0], [-1], [{}], [1, "other"]):
            with self.subTest(value=value):
                self.assertEqual(_resolve_refs(value, {"1": "entry"}), [])

    def test_references_are_local_to_filtered_chunk(self):
        entries = [ChatHistoryEntry("2026-01-01", "system", "跳过", entry_id="system")]
        entries.extend(
            ChatHistoryEntry("2026-01-01", "user", str(i), entry_id=f"id-{i}")
            for i in range(MAX_CURATION_CHUNK_MESSAGES + 1)
        )
        store = Mock()
        store.list_memories.return_value = []
        client = Mock()
        client.complete_raw.return_value = json.dumps({"operations": [
            {"op": "add", "content": "用户正在开发游戏", "source_refs": [1], "confidence": 0.9}
        ]})
        MemoryCurator(client, store).curate_entries(entries)
        self.assertEqual(
            [call.args[0]["evidence_entry_ids"] for call in store.create_memory.call_args_list],
            [["id-0"], [f"id-{MAX_CURATION_CHUNK_MESSAGES}"]],
        )

    def test_separate_citations_preserve_batch_and_retry(self):
        entries = [
            ChatHistoryEntry("2026-01-01", "user", text, entry_id=key)
            for key, text in [("a", "喜欢咖啡"), ("b", "每隔37分钟备份"), ("c", "保留17份")]
        ]
        client = Mock()
        client.complete_raw.return_value = json.dumps({"operations": [
            {"op": "add", "content": "用户喜欢咖啡", "source_refs": ["1"], "confidence": 0.9},
            {"op": "add", "content": "用户要求定期备份", "source_refs": [2, "3", 2], "confidence": 0.9},
        ]})
        store = Mock()
        store.list_memories.return_value = []
        curator = MemoryCurator(client, store)
        self.assertEqual(curator.curate_entries(entries).created, 2)
        records = []
        for call in store.create_memory.call_args_list:
            args = call.args[0]
            metadata = _memory_metadata(args, scope_id="alice")
            self.assertEqual(metadata["source_entry_ids"], ["a", "b", "c"])
            records.append({"id": str(len(records)), "content": args["content"], "metadata": metadata})
        self.assertEqual(records[0]["metadata"]["evidence_entry_ids"], ["a"])
        self.assertEqual(records[1]["metadata"]["evidence_entry_ids"], ["b", "c"])
        store.list_memories.return_value = records
        self.assertEqual(curator.curate_entries(entries).ignored, 2)
        self.assertEqual(store.create_memory.call_count, 2)
        store.update_memory.assert_not_called()

    def test_old_records_and_edits(self):
        old = {"metadata": {"source_entry_ids": ["old"]}}
        updated = _memory_metadata(
            {"source_entry_ids": ["new"], "evidence_entry_ids": ["new"]},
            scope_id="alice", existing=old,
        )
        self.assertEqual(updated["source_entry_ids"], ["old", "new"])
        self.assertEqual(updated["evidence_entry_ids"], ["new"])
        edited = _memory_metadata({"source": "explicit"}, scope_id="alice", existing={"metadata": updated})
        self.assertEqual(edited["evidence_entry_ids"], [])
        self.assertEqual(edited["source_entry_ids"], ["old", "new"])

    def test_missing_or_invalid_refs_keep_batch_only(self):
        for fields in ({}, {"source_refs": [1, 9]}):
            client = Mock()
            client.complete_raw.return_value = json.dumps({"operations": [
                {"op": "add", "content": "用户喜欢咖啡", "confidence": 0.9, **fields},
            ]})
            store = Mock()
            store.list_memories.return_value = []
            MemoryCurator(client, store).curate_entries([
                ChatHistoryEntry("2026-01-01", "user", "喜欢咖啡", entry_id="a")
            ])
            metadata = _memory_metadata(store.create_memory.call_args.args[0], scope_id="alice")
            self.assertEqual(metadata["source_entry_ids"], ["a"])
            self.assertEqual(metadata["evidence_entry_ids"], [])
