# LendBridge — P2P Lending Platform

A full-stack peer-to-peer lending platform built with Flask + SQLite. Production-ready architecture, clean financial logic, and a premium dark UI.

## Quick Start

```bash
# Install Flask (only dependency)
pip install flask

# Run the app
python3 app.py

# Open http://localhost:5000
```

Or use the convenience script:
```bash
./run.sh
```

## Demo Credentials
| Role     | Email                  | Password |
|----------|------------------------|----------|
| Lender   | lender@demo.com        | demo123  |
| Borrower | borrower@demo.com      | demo123  |

## Architecture

```
lendbridge/
├── app.py              ← Flask app, routes, business logic
├── lendbridge.db       ← SQLite database (auto-created)
├── seed_demo.py        ← Demo data seeder
├── run.sh              ← Convenience startup script
├── requirements.txt    ← Dependencies (just Flask)
├── templates/
│   ├── base.html               ← Layout, nav, notifications
│   ├── index.html              ← Landing page
│   ├── login.html / signup.html
│   ├── dashboard_lender.html   ← Lender portfolio view
│   ├── dashboard_borrower.html ← Borrower + credit score
│   ├── marketplace.html        ← Browse & filter proposals
│   ├── new_proposal.html       ← Lender: post proposal
│   ├── kyc.html                ← Document upload & verification
│   ├── loan_detail.html        ← Loan + repayment history
│   └── transactions.html       ← Full transaction log
└── static/
    └── uploads/                ← KYC document storage
```

## Database Schema

| Table            | Purpose |
|------------------|---------|
| `users`          | Lenders & borrowers with role separation |
| `kyc_documents`  | Uploaded identity documents with status |
| `loan_proposals` | Lender offers (open/accepted/closed) |
| `active_loans`   | Live loans with EMI tracking |
| `transactions`   | All financial events (disbursal, EMI, fees) |
| `notifications`  | In-app notification system |

## Features Implemented

### Phase 1: Architecture ✅
- Full ER schema with foreign key constraints
- WAL journal mode for concurrent writes
- SQLite with PRAGMA foreign_keys=ON

### Phase 2: Core Backend ✅
- JWT-style session auth with role separation (lender/borrower)
- Loan proposal CRUD endpoints
- Marketplace API with filtering (amount, rate, tenure)
- **Atomic acceptance** — `SELECT changes()` race condition prevention

### Phase 3: Verification ✅
- KYC file upload (PDF, JPG, PNG — up to 16MB)
- Document type classification (Aadhaar, PAN, Passport, etc.)
- **Sandbox auto-approval** (swap `execute("UPDATE...status='approved'")` with real API)
- **Logic-based credit scoring** (300–850 range):
  - KYC verified: +75 pts
  - Each on-time repayment: +5 pts
  - Each late fee: -20 pts
  - Completed loans: +50 pts
  - Defaulted loans: -100 pts

### Phase 4: Financial Transactions ✅
- Disbursement recording on loan acceptance
- **Standard reducing-balance EMI formula**: `P * r * (1+r)^n / ((1+r)^n - 1)`
- Monthly EMI repayment with balance tracking
- **Late fee logic**: 2% penalty if payment after due date
- Full transaction ledger with payer/payee tracking

### Phase 5: Frontend ✅
- Dark luxury fintech aesthetic (navy + gold + Playfair Display)
- Lender dashboard: portfolio view, EMI calculator, proposal management
- Borrower dashboard: credit score gauge, KYC checklist, loan management
- Filterable marketplace with proposal cards
- Drag & drop KYC upload with live preview
- Real-time EMI calculator (no page refresh)
- Modal confirmation for loan acceptance
- Animated notifications panel

### Phase 6: Automation Ready ✅
- Due date tracking in `active_loans.next_due_date`
- Late fee auto-applied on overdue payment
- Notification system wired throughout

**To add Celery scheduler:**
```python
# celery_tasks.py
from celery import Celery
from datetime import date, timedelta

app = Celery('lendbridge', broker='redis://localhost:6379')

@app.task
def check_due_dates():
    # Query loans due in 3 days
    # Send email/SMS via Twilio/SendGrid
```

## Upgrading to Production

### PostgreSQL
```python
# Replace SQLite with PostgreSQL
import psycopg2
DB_URL = os.environ['DATABASE_URL']
```

### Payment Gateway (Razorpay)
```python
import razorpay
client = razorpay.Client(auth=(KEY_ID, KEY_SECRET))
order = client.order.create({'amount': emi_paisa, 'currency': 'INR'})
```

### Real KYC API (Shufti Pro)
```python
import requests
response = requests.post('https://api.shuftipro.com/identity', 
    json={'document': base64_doc, 'verification_type': 'id_card'})
```

### AI Credit Scoring (Phase 3 Advanced)
```python
from sklearn.linear_model import LogisticRegression
import pandas as pd

# Features: payment_history, loan_count, avg_tenure, kyc_status
model = LogisticRegression()
model.fit(X_train, y_train)  # y: 0=low_risk, 1=high_risk
risk = model.predict_proba([borrower_features])[0][1]
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Landing page |
| GET/POST | `/signup` | User registration |
| GET/POST | `/login` | Authentication |
| GET | `/dashboard` | Role-aware dashboard |
| GET | `/marketplace` | Browse proposals |
| GET/POST | `/proposal/new` | Create loan proposal |
| POST | `/proposal/<id>/accept` | Accept proposal (atomic) |
| GET/POST | `/kyc` | KYC document upload |
| GET | `/loan/<id>` | Loan detail + transactions |
| POST | `/loan/<id>/repay` | Pay monthly EMI |
| GET | `/transactions` | Transaction history |
| GET | `/api/emi-calculator` | Live EMI calculation |
| POST | `/api/notifications/read` | Mark notifications read |
