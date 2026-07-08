#!/bin/bash
cd "$(dirname "$0")"
echo "🔷 LendBridge P2P Lending Platform"
echo "=================================="

# Initialize DB
python3 -c "from app import init_db; init_db()" 2>/dev/null

# Seed demo data
python3 seed_demo.py 2>/dev/null

echo ""
echo "🌐 Starting server at http://localhost:5000"
echo "📖 Demo: lender@demo.com / borrower@demo.com (pass: demo123)"
echo ""
FLASK_APP=app.py FLASK_ENV=development python3 app.py
