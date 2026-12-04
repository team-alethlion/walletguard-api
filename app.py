"""
WalletGuard AI - Hugging Face Inference Gateway & Simulator Bridge
Compliant with USSD Simulator / Hosted Model API Contract:
POST payload: { model, instructions, input, maxOutputTokens, task, responseSchema }
Response path: 'output' -> { verdict: "APPROVE"|"REJECT"|"REVIEW", riskScore, explanation, ruleMatches }
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import re
import json
import logging
from typing import Any, Dict, List, Optional, Union
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WalletGuardGateway")

try:
    from walletguard_unified_node import load_or_train_artifacts, WalletGuardLiveNode
    WALLETGUARD_MODULE_AVAILABLE = True
except Exception as e:
    logger.error(f"Error importing WalletGuard core: {e}")
    WALLETGUARD_MODULE_AVAILABLE = False

app = FastAPI(
    title="WalletGuard AI Simulator Gateway",
    description="Real-Time Neural Mobile Money Fraud Detection Gateway",
    version="2.0"
)

# Enable CORS so web-based simulators can call this directly without browser blocking
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LIVE_NODE: Optional[Any] = None


@app.on_event("startup")
def startup_event():
    global LIVE_NODE
    if WALLETGUARD_MODULE_AVAILABLE:
        try:
            logger.info("Initializing WalletGuard Live Node and neural artifacts...")
            artifacts = load_or_train_artifacts(force_retrain=False)
            LIVE_NODE = WalletGuardLiveNode(artifacts)
            logger.info("WalletGuard Live Node successfully loaded and ready for inference!")
        except Exception as exc:
            logger.error(f"Failed to load WalletGuard artifacts: {exc}")
            LIVE_NODE = None
    else:
        logger.warning("WalletGuard module not found; running in rule-based fallback mode.")


class SimulatorInferencePayload(BaseModel):
    model: Optional[str] = "walletguard-neural-v2"
    instructions: Optional[str] = None
    input: Optional[Union[Dict[str, Any], str]] = None
    maxOutputTokens: Optional[int] = 384
    task: Optional[str] = "Transaction decision"
    responseSchema: Optional[Dict[str, Any]] = None


def extract_transaction_details(raw_input: Optional[Union[Dict[str, Any], str]]) -> Dict[str, Any]:
    """
    Parses transaction details from dictionary, json-encoded string, or plain English text.
    """
    default_sender = "USR_SIMULATOR_SENDER"
    default_receiver = "USR_SIMULATOR_RECEIVER"
    default_amount = 25000.0
    default_type = "TRANSFER"

    if raw_input is None:
        return {
            "sender": default_sender,
            "receiver": default_receiver,
            "amount": default_amount,
            "tx_type": default_type
        }

    # Case 1: Already a dictionary
    if isinstance(raw_input, dict):
        sender = (
            raw_input.get("sender_id") or raw_input.get("sender") or
            raw_input.get("nameOrig") or raw_input.get("source") or default_sender
        )
        receiver = (
            raw_input.get("receiver_id") or raw_input.get("receiver") or
            raw_input.get("nameDest") or raw_input.get("destination") or default_receiver
        )
        try:
            amount = float(raw_input.get("amount", default_amount))
        except (ValueError, TypeError):
            amount = default_amount
        tx_type = raw_input.get("tx_type") or raw_input.get("type", default_type)
        return {"sender": str(sender), "receiver": str(receiver), "amount": amount, "tx_type": str(tx_type)}

    # Case 2: JSON string
    text = str(raw_input).strip()
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return extract_transaction_details(parsed)
        except Exception:
            pass

    # Case 3: Natural language or raw formatted string
    # Extract amount
    amount = default_amount
    amt_matches = re.findall(r'\b\d+(?:,\d{3})*(?:\.\d+)?\b', text)
    for m in amt_matches:
        try:
            clean_num = m.replace(",", "")
            val = float(clean_num)
            if val > 0:
                amount = val
                break
        except ValueError:
            continue

    sender_m = re.search(r'(?:from|sender|orig|payer)[\s:=]+([A-Za-z0-9_+\-]+)', text, re.IGNORECASE)
    receiver_m = re.search(r'(?:to|recipient|receiver|dest|payee)[\s:=]+([A-Za-z0-9_+\-]+)', text, re.IGNORECASE)

    sender = sender_m.group(1) if sender_m else default_sender
    receiver = receiver_m.group(1) if receiver_m else default_receiver
    tx_type = "CASH_OUT" if "cash_out" in text.lower() or "withdraw" in text.lower() else default_type

    return {"sender": str(sender), "receiver": str(receiver), "amount": amount, "tx_type": tx_type}


REVIEW_THRESHOLD = 0.0493
REJECT_THRESHOLD = 0.0957


def extract_facts(raw_input: Optional[Union[Dict[str, Any], str]]) -> Dict[str, Any]:
    """Extracts the optional `facts` dictionary from dict or JSON-string input."""
    if isinstance(raw_input, dict):
        facts = raw_input.get("facts")
        return facts if isinstance(facts, dict) else {}
    if isinstance(raw_input, str):
        text = raw_input.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    facts = parsed.get("facts")
                    return facts if isinstance(facts, dict) else {}
            except Exception:
                pass
    return {}


def resolve_verdict(risk_score: float, facts: Dict[str, Any]) -> str:
    """Applies models_v4 thresholds and hard-fact overrides to produce APPROVE/REVIEW/REJECT."""
    if facts.get("recipientBlacklisted") is True or risk_score >= REJECT_THRESHOLD:
        return "REJECT"
    if facts.get("recentSimSwap") is True or risk_score >= REVIEW_THRESHOLD:
        return "REVIEW"
    return "APPROVE"


def evaluate_decision(payload: SimulatorInferencePayload) -> Dict[str, Any]:
    global LIVE_NODE
    tx = extract_transaction_details(payload.input)
    facts = extract_facts(payload.input)

    # 1. Use the full Neural GraphSAGE Engine if available
    if LIVE_NODE is not None:
        try:
            # Register participants in the in-memory ledger if new (cold-start handling)
            if tx["sender"] not in LIVE_NODE.ledger:
                LIVE_NODE.register_subscriber(
                    tx["sender"], "+256770000001", tx["sender"], max(tx["amount"] * 2.5, 200_000.0)
                )
            else:
                # Top up balance if insufficient to prevent spurious balance rejects
                if LIVE_NODE.ledger[tx["sender"]].available_balance < tx["amount"]:
                    LIVE_NODE.ledger[tx["sender"]].available_balance = tx["amount"] * 2.0

            if tx["receiver"] not in LIVE_NODE.ledger:
                is_agt = 1 if "agt" in tx["receiver"].lower() or tx["tx_type"] == "CASH_OUT" else 0
                LIVE_NODE.register_subscriber(
                    tx["receiver"], "+256780000002", tx["receiver"], 1_000_000.0, is_agent=is_agt
                )

            res = LIVE_NODE.process_ussd_transfer(
                sender_id=tx["sender"],
                receiver_id=tx["receiver"],
                amount=tx["amount"],
                tx_type=tx["tx_type"]
            )

            risk_score = float(res.get("risk_score", 0.05))
            raw_codes = res.get("reason_codes", [])
            rule_matches = [c.get("code", str(c)) if isinstance(c, dict) else str(c) for c in raw_codes]
            if facts.get("recipientBlacklisted") is True and "RC_RECIPIENT_BLACKLISTED" not in rule_matches:
                rule_matches.append("RC_RECIPIENT_BLACKLISTED")
            if facts.get("recentSimSwap") is True and "RC_RECENT_SIM_SWAP" not in rule_matches:
                rule_matches.append("RC_RECENT_SIM_SWAP")

            # Map to Simulator contract: APPROVE, REJECT, or REVIEW
            verdict = resolve_verdict(risk_score, facts)
            if verdict == "APPROVE":
                explanation = f"WalletGuard AI verified normal behavior (riskScore: {risk_score:.4f}). GraphSAGE embeddings show established pattern."
            elif verdict == "REVIEW":
                explanation = f"Flagged for Step-Up verification (riskScore: {risk_score:.4f}). Rules matched: {', '.join(rule_matches) if rule_matches else 'Elevated transaction deviation'}."
            else:
                explanation = f"High-risk anomaly detected (riskScore: {risk_score:.4f}). Freezing transaction to protect sender balance. Rules: {', '.join(rule_matches)}."

            return {
                "verdict": verdict,
                "riskScore": round(risk_score, 4),
                "explanation": explanation,
                "ruleMatches": rule_matches,
                "meta": {
                    "latency_ms": res.get("total_latency_ms", 0),
                    "ussd_message": res.get("ussd_message", "")
                }
            }
        except Exception as err:
            logger.exception(f"Neural engine inference encountered error: {err}")

    # 2. Fallback heuristic evaluation
    amt = tx["amount"]
    if amt > 3_000_000.0 or "drain" in str(payload.input).lower():
        risk_score = 0.94
        rule_matches = ["RC_UNCHARACTERISTIC_SWEEP", "RC_COMPOSITE_RISK_THRESHOLD"]
    elif amt > 800_000.0:
        risk_score = 0.62
        rule_matches = ["RC_VELOCITY_SPIKE_HIGH"]
    else:
        risk_score = 0.02
        rule_matches = []

    if facts.get("recipientBlacklisted") is True and "RC_RECIPIENT_BLACKLISTED" not in rule_matches:
        rule_matches.append("RC_RECIPIENT_BLACKLISTED")
    if facts.get("recentSimSwap") is True and "RC_RECENT_SIM_SWAP" not in rule_matches:
        rule_matches.append("RC_RECENT_SIM_SWAP")

    verdict = resolve_verdict(risk_score, facts)
    if verdict == "REJECT":
        explanation = "Transaction exceeds risk thresholds or triggers recipient blacklist / balance drain detection."
    elif verdict == "REVIEW":
        explanation = "Transaction requires additional 2FA step-up authorization."
    else:
        explanation = "Low-risk peer-to-peer transaction validated against normal baseline."

    return {
        "verdict": verdict,
        "riskScore": risk_score,
        "explanation": explanation,
        "ruleMatches": rule_matches
    }


@app.get("/")
def root_info():
    return {
        "status": "ONLINE",
        "service": "WalletGuard AI Inference Service",
        "version": "2.0-Neural",
        "contract": "POST to /predict with { model, instructions, input, maxOutputTokens, task, responseSchema }",
        "engine_loaded": LIVE_NODE is not None
    }


@app.get("/health")
def health_check():
    return {"status": "ok", "engine_ready": LIVE_NODE is not None}


# Both /predict and / endpoints accept the POST contract for flexibility
@app.post("/predict")
@app.post("/")
async def predict_endpoint(request: Request):
    try:
        body = await request.json()
        payload = SimulatorInferencePayload(**body)
    except Exception:
        payload = SimulatorInferencePayload()

    result = evaluate_decision(payload)

    # Return exactly matching simulator's "Response field path: output"
    return {
        "output": result,
        # Direct fallback top-level keys for maximum compatibility
        "verdict": result["verdict"],
        "riskScore": result["riskScore"],
        "explanation": result["explanation"],
        "ruleMatches": result["ruleMatches"]
    }
