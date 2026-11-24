"""
Comprehensive Verification Test for WalletGuard AI Model & Simulator Gateway
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import json
from walletguard_unified_node import load_or_train_artifacts, WalletGuardLiveNode
import app

def run_tests():
    print("=" * 70)
    print(" WALLETGUARD AI: NEURAL MODEL VERIFICATION TEST SUITE ")
    print("=" * 70)

    # 1. Load Artifacts
    print("\n[TEST 1] Loading pre-trained neural bundle (walletguard_neural_bundle.pt)...")
    t0 = time.perf_counter()
    artifacts = load_or_train_artifacts(force_retrain=False)
    load_time = (time.perf_counter() - t0) * 1000.0
    print(f"  Artifacts loaded in {load_time:.2f} ms")
    print(f"  - Model Architecture: {type(artifacts['model']).__name__}")
    print(f"  - PR-AUC Benchmark on Test: {artifacts.get('test_pr_auc', 'N/A')}")
    print(f"  - Step-Up Threshold: {artifacts.get('step_up_thresh'):.4f}")
    print(f"  - Freeze Threshold: {artifacts.get('freeze_thresh'):.4f}")
    print(f"  - Ensemble Weight: {artifacts.get('w_ensemble'):.2f}")
    assert artifacts["model"] is not None, "Model is None!"
    print("  --> PASS: Neural Bundle is intact and valid.")

    # 2. Initialize Live USSD Node
    print("\n[TEST 2] Initializing WalletGuardLiveNode in-memory ledger & GraphSAGE engine...")
    node = WalletGuardLiveNode(artifacts)
    node.register_subscriber("USR_ALICE", "+256770111222", "Alice Nalubega", 500_000.0, is_agent=0)
    node.register_subscriber("USR_BOB", "+256700333444", "Bob Kato", 200_000.0, is_agent=0)
    node.register_subscriber("AGT_KAMPALA", "+256780999000", "Kampala Cash Agent", 10_000_000.0, is_agent=1)
    print("  Subscribers registered: Alice (500k UGX), Bob (200k UGX), Agent Kampala (10M UGX)")
    print("  --> PASS: Live Node initialized successfully.")

    # 3. Test Normal P2P Transfer (Should ALLOW / low risk)
    print("\n[TEST 3] Testing Normal P2P Transfer (35,000 UGX: Alice -> Bob)...")
    t0 = time.perf_counter()
    normal_res = node.process_ussd_transfer("USR_ALICE", "USR_BOB", 35_000.0, "TRANSFER")
    dur_normal = (time.perf_counter() - t0) * 1000.0
    print(f"  Verdict: {normal_res['verdict']}")
    print(f"  Risk Score: {normal_res['risk_score']:.4f}")
    print(f"  Latency: {normal_res['total_latency_ms']:.2f} ms (internal) | {dur_normal:.2f} ms (wall-clock)")
    print(f"  USSD Message: {normal_res['ussd_message']}")
    print(f"  Reason Codes: {normal_res['reason_codes']}")
    assert normal_res['verdict'] == "ALLOW", f"Expected ALLOW but got {normal_res['verdict']}"
    print("  --> PASS: Normal transfer safely APPROVED.")

    # 4. Test Fraud Drain / Cash-out Attack (Should Trigger FREEZE / REJECT)
    print("\n[TEST 4] Testing Balance Drain Cash-Out Attack (465,000 UGX sweep: Alice -> Agent)...")
    t0 = time.perf_counter()
    fraud_res = node.process_ussd_transfer("USR_ALICE", "AGT_KAMPALA", 465_000.0, "CASH_OUT")
    dur_fraud = (time.perf_counter() - t0) * 1000.0
    print(f"  Verdict: {fraud_res['verdict']}")
    print(f"  Risk Score: {fraud_res['risk_score']:.4f}")
    print(f"  Latency: {fraud_res['total_latency_ms']:.2f} ms (internal) | {dur_fraud:.2f} ms (wall-clock)")
    print(f"  Reason Codes: {[rc['code'] for rc in fraud_res['reason_codes']]}")
    print(f"  USSD Message: {fraud_res['ussd_message']}")
    assert fraud_res['verdict'] in ("FREEZE", "STEP-UP AUTH"), f"Expected high risk verdict but got {fraud_res['verdict']}"
    print("  --> PASS: Suspicious drain successfully INTERCEPTED.")

    # 5. Test Simulator Gateway Integration Contract
    print("\n[TEST 5] Testing Simulator Gateway (app.py) End-to-End Contract...")
    # Initialize gateway with the live node
    app.LIVE_NODE = node

    # Case A: Normal transfer via Simulator Payload
    sim_payload_normal = app.SimulatorInferencePayload(
        model="walletguard-neural-v2",
        instructions="Assess the connected transaction using only supplied facts.",
        input={
            "sender_id": "USR_BOB",
            "receiver_id": "USR_ALICE",
            "amount": 20_000.0,
            "tx_type": "TRANSFER"
        },
        task="Transaction decision"
    )
    decision_normal = app.evaluate_decision(sim_payload_normal)
    print("\n  Simulator Response (Normal Transaction):")
    print(f"    - verdict: {decision_normal['verdict']}")
    print(f"    - riskScore: {decision_normal['riskScore']}")
    print(f"    - explanation: {decision_normal['explanation']}")
    print(f"    - ruleMatches: {decision_normal['ruleMatches']}")
    assert decision_normal['verdict'] == "APPROVE"

    # Case B: Fraudulent cash-out via Simulator Payload
    sim_payload_fraud = app.SimulatorInferencePayload(
        model="walletguard-neural-v2",
        instructions="Assess the connected transaction using only supplied facts.",
        input={
            "sender_id": "USR_BOB",
            "receiver_id": "AGT_KAMPALA",
            "amount": 195_000.0, # sweeping out 97.5% of Bob's remaining balance
            "tx_type": "CASH_OUT"
        },
        task="Transaction decision"
    )
    decision_fraud = app.evaluate_decision(sim_payload_fraud)
    print("\n  Simulator Response (Suspicious Cash-out):")
    print(f"    - verdict: {decision_fraud['verdict']}")
    print(f"    - riskScore: {decision_fraud['riskScore']}")
    print(f"    - explanation: {decision_fraud['explanation']}")
    print(f"    - ruleMatches: {decision_fraud['ruleMatches']}")
    assert decision_fraud['verdict'] in ("REJECT", "REVIEW")

    print("\n" + "=" * 70)
    print(" ALL TESTS PASSED! WALLETGUARD AI MODEL TRULY WORKS AS EXPECTED! ")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
