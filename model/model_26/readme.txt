Model 26: Harvest 4 Completed Kaggle Shards (38 private wins vs 128,032 frontier!) + 128,032 Frontier Sync -> 127,994

Source: Model/model26/merge_p7.py
Harvest script: Other/harvest_p7.py

Method:
- Harvested 56 core-hours of completed Kaggle CPU shards (krittanutsomtuas/s26-m20-shard-0..3 running triwalk_v2 on Model/model20): 39 wins, 814 equal-length distinct DAG variants.
- Downloaded overnight public frontier updates (128,032: ozertuu, ishankarnick, rosswade; plus alexchilton, bytetraveller 128051, hboyang 128063, viktorbarbarich 128092) into Data/external/kernels_p7/.
- Validated every puzzle through Other/validator.py and UTF-8 cell size <= 131072 bytes.
- Rebuilt Other/lineage_bank.jsonl (954/1,000 puzzles with >=2 distinct lineages within best_len + 10, avg 3.46, max 8).
