---
title: WalletGuard AI Simulator Gateway
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# WalletGuard AI: Live Mobile Money Fraud Gatekeeper API

Real-time inference endpoint for **WalletGuard AI (Inductive GraphSAGE + Anomaly Detection)**, specifically formatted to connect to the **Mobile Money USSD Simulator**.

## API Contract
* **Method:** `POST`
* **Endpoints:** `/predict` or `/`
* **JSON Contract Accepted:**
  ```json
  {
    "model": "walletguard-neural-v2",
    "instructions": "Assess the connected transaction using only supplied facts...",
    "input": {
      "sender_id": "USR_NAKATO",
      "receiver_id": "AGT_KAMPALA",
      "amount": 480000.0,
      "tx_type": "CASH_OUT"
    },
    "maxOutputTokens": 384,
    "task": "Transaction decision",
    "responseSchema": {}
  }
  ```
* **Output Format:**
  ```json
  {
    "output": {
      "verdict": "APPROVE | REJECT | REVIEW",
      "riskScore": 0.08,
      "explanation": "WalletGuard AI verified normal behavior...",
      "ruleMatches": []
    }
  }
  ```
"# walletguard-api" 
"# walletguard-api" 
