#!/bin/bash
# StellarAI Banking Demo Launcher
# Quick script to demonstrate the banking use case

echo "🏦 StellarAI Banking Use Case Demo Launcher"
echo "==========================================="
echo ""

# Check if we're in the right directory
if [ ! -f "stellarai_webapp.py" ]; then
    echo "❌ Please run this script from the stellarAI directory"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Please run setup.sh first."
    exit 1
fi

echo "Choose your demo option:"
echo ""
echo "1. 📊 Command Line Demo (Quick)"
echo "2. 🌐 Web Browser Demo (Interactive)"  
echo "3. 📱 Both (CLI first, then web)"
echo "4. 📖 View Business Case Documentation"
echo ""

read -p "Enter your choice (1-4): " choice

case $choice in
    1)
        echo ""
        echo "🚀 Running StellarAI Banking CLI Demo..."
        echo "This will show the complete business case simulation."
        echo ""
        read -p "Press Enter to start..."
        .venv/bin/python run_banking_demo.py
        echo ""
        echo "✅ Demo completed! Check the results above."
        ;;
        
    2)
        echo ""
        echo "🌐 Launching StellarAI Web App..."
        echo "Open your browser to: http://localhost:8501"
        echo "Then select '🏦 Banking Use Case' from the sidebar"
        echo ""
        echo "Press Ctrl+C to stop the web server"
        .venv/bin/python -m streamlit run stellarai_webapp.py
        ;;
        
    3)
        echo ""
        echo "📊 First, running CLI demo..."
        .venv/bin/python run_banking_demo.py
        echo ""
        echo "✅ CLI demo completed!"
        echo ""
        echo "🌐 Now launching web app..."
        echo "Open your browser to: http://localhost:8501"
        echo "Select '🏦 Banking Use Case' from the sidebar for interactive demo"
        echo ""
        echo "Press Ctrl+C to stop the web server"
        .venv/bin/python -m streamlit run stellarai_webapp.py
        ;;
        
    4)
        echo ""
        echo "📖 Opening Banking Use Case Documentation..."
        if command -v open >/dev/null 2>&1; then
            open BANKING_USE_CASE.md
        elif command -v xdg-open >/dev/null 2>&1; then
            xdg-open BANKING_USE_CASE.md
        else
            echo "Please open BANKING_USE_CASE.md in your preferred text editor"
            echo "Location: $(pwd)/BANKING_USE_CASE.md"
        fi
        ;;
        
    *)
        echo "❌ Invalid choice. Please run the script again."
        exit 1
        ;;
esac

echo ""
echo "🎉 Thanks for trying StellarAI Banking Demo!"
echo ""
echo "📄 Business case: BANKING_USE_CASE.md"
echo "💻 Technical demo: run_banking_demo.py" 
echo "🌐 Web interface: http://localhost:8501"
echo "📁 Full code: examples/banking_credit_risk.py"
