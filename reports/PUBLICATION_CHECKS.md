# Publication checks

Prepared on 2026-12-21 (Asia/Shanghai).

The original root project suite passed 43 tests; three added portable-launcher tests passed separately. The selected complete pi0.5 deployment test directory passed 131 tests with 6 skips: two need the external modern LeRobot dataset package; four need the separately installed R1-7A reference. Test runs used synthetic observations/actions, fake hardware and local mock services. No motors or real models were exercised. A stale dataset-runner namespace was aligned with the live parser defaults; fake-camera fixtures were made independent of local USB devices.

The parent GIT/check_publication.py audits the Git index for large/model/data payloads, nested repositories, common credential signatures, syntax and authored relative links. Its scope does not certify absence of every possible secret or third-party license obligation. Source inventories are in SOURCE_MANIFEST.json.

A fresh export of the staged source passed the combined project + pi0.5 deployment suite: **177 passed, 6 skipped**. No model weights or original project source directories were required by those checks; installed dependency environments were reused.
