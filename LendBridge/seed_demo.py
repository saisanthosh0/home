"""Seed demo data for LendBridge testing."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from app import app, init_db, hash_password, calc_emi, add_notification
import sqlite3, uuid
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), 'lendbridge.db')

def seed():
    init_db()
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")

    print("Seeding demo data...")

    # Demo users
    lender_id = str(uuid.uuid4())
    borrower_id = str(uuid.uuid4())

    try:
        db.execute("INSERT INTO users VALUES (?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                   [lender_id, 'lender@demo.com', hash_password('demo123'),
                    'Priya Sharma', '+91 98765 43210', 'lender', 1, 720])
        db.execute("INSERT INTO users VALUES (?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                   [borrower_id, 'borrower@demo.com', hash_password('demo123'),
                    'Arjun Patel', '+91 87654 32109', 'borrower', 1, 625])
        print("  ✓ Created demo users")
    except: print("  ℹ Demo users already exist")

    # KYC for borrower
    try:
        db.execute("INSERT INTO kyc_documents VALUES (?,?,?,?,?,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)",
                   [str(uuid.uuid4()), borrower_id, 'Aadhaar Card', 'demo_aadhaar.jpg', 'approved'])
        db.execute("INSERT INTO kyc_documents VALUES (?,?,?,?,?,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)",
                   [str(uuid.uuid4()), borrower_id, 'Bank Statement', 'demo_bank.pdf', 'approved'])
        print("  ✓ Created KYC documents")
    except: pass

    # Loan proposals
    proposals = [
        (150000, 12.0, 24, 'Business', 'Working capital for retail business expansion. Flexible repayment terms.'),
        (75000, 14.5, 18, 'Personal', 'Personal loan for home renovation. Strong income history.'),
        (500000, 10.5, 36, 'Home Renovation', 'Home renovation loan. Property backed, lower risk.'),
        (25000, 16.0, 12, 'Education', 'Short-term education loan for professional certification course.'),
        (200000, 11.5, 24, 'Medical', 'Medical emergency loan. Quick disbursal needed.'),
    ]

    prop_ids = []
    for amt, rate, tenure, purpose, desc in proposals:
        pid = str(uuid.uuid4())
        try:
            db.execute("INSERT INTO loan_proposals VALUES (?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                       [pid, lender_id, amt, rate, tenure, purpose, desc, 500, 'open'])
            prop_ids.append((pid, amt, rate, tenure))
        except: pass
    print(f"  ✓ Created {len(proposals)} loan proposals")

    # One active loan (accepted)
    if prop_ids:
        pid, amt, rate, tenure = prop_ids[0]
        loan_id = str(uuid.uuid4())
        emi = calc_emi(amt, rate, tenure)
        try:
            db.execute("UPDATE loan_proposals SET status='accepted' WHERE id=?", [pid])
            db.execute("INSERT INTO active_loans VALUES (?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP,?,?)",
                       [loan_id, pid, lender_id, borrower_id, amt, rate, tenure,
                        emi, amt, (datetime.now() + timedelta(days=15)).strftime('%Y-%m-%d'), 'active'])
            db.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                       [str(uuid.uuid4()), loan_id, lender_id, borrower_id,
                        amt, 'disbursement', 'completed', 'Loan disbursement'])
            # 3 repayments already made
            balance = amt
            for i in range(3):
                balance = max(0, balance - emi)
                db.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,CURRENT_TIMESTAMP,?)",
                           [str(uuid.uuid4()), loan_id, borrower_id, lender_id,
                            emi, 'repayment', 'completed', f'EMI #{i+1}',])
            db.execute("UPDATE active_loans SET outstanding_balance=? WHERE id=?", [round(balance,2), loan_id])
            print("  ✓ Created active loan with 3 repayments")
        except Exception as e:
            print(f"  ℹ Active loan: {e}")

    db.commit()
    db.close()
    print("\n✅ Demo data seeded!")
    print("\nDemo Credentials:")
    print("  Lender:   lender@demo.com   / demo123")
    print("  Borrower: borrower@demo.com / demo123")

if __name__ == '__main__':
    with app.app_context():
        seed()
