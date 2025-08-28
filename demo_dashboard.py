#!/usr/bin/env python3
"""
StellarAI Home Dashboard Demo
Demonstrates what data and results appear on the home page after training runs.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_sample_dashboard_data():
    """Create sample data to show what appears on the StellarAI home dashboard."""
    
    print("🏠 StellarAI Home Dashboard - Sample Data Preview")
    print("=" * 60)
    
    # Sample run history (what would appear after multiple training sessions)
    sample_runs = [
        {
            'timestamp': '2025-08-29 09:15:23',
            'epochs': 50,
            'final_loss': 0.234,
            'final_accuracy': 0.876,
            'dataset_type': 'Binary Classification',
            'samples': 1000,
            'network_size': '2-8-1'
        },
        {
            'timestamp': '2025-08-29 10:22:41', 
            'epochs': 100,
            'final_loss': 0.145,
            'final_accuracy': 0.923,
            'dataset_type': 'Multi-class Classification',
            'samples': 2000,
            'network_size': '2-12-3'
        },
        {
            'timestamp': '2025-08-29 11:45:12',
            'epochs': 50,
            'final_loss': 0.067,
            'final_accuracy': 0.891,
            'dataset_type': 'Banking Credit Risk',
            'samples': 5000,
            'network_size': '10-16-12-8-1'
        },
        {
            'timestamp': '2025-08-29 14:30:55',
            'epochs': 75,
            'final_loss': 0.123,
            'final_accuracy': 0.901,
            'dataset_type': 'Regression',
            'samples': 1500,
            'network_size': '1-10-1'
        }
    ]
    
    # Current status example
    current_status = {
        'network_created': True,
        'network_size': '10-16-12-8-1',
        'network_compiled': True,
        'optimizer': 'adam',
        'data_samples': 5000,
        'data_features': 10,
        'data_type': 'Banking Credit Risk',
        'saved_models': 3
    }
    
    # Latest training results
    latest_results = {
        'final_accuracy': 0.891,
        'training_time': 15.2,
        'epochs': 50,
        'model_type': 'Banking Credit Risk Assessment',
        'timestamp': '2025-08-29 11:45:12'
    }
    
    # Sample data preview
    sample_data_preview = {
        'type': 'Banking Credit Risk Assessment',
        'samples': 5000,
        'features': 10,
        'high_risk_rate': '34.7%',
        'timestamp': '2025-08-29 11:30:45'
    }
    
    print("\n📊 DASHBOARD OVERVIEW:")
    print("=" * 40)
    print(f"✅ Network Status: {'Ready' if current_status['network_created'] else 'Not Created'}")
    print(f"📈 Data Samples: {current_status['data_samples']:,}")
    print(f"💾 Saved Models: {current_status['saved_models']}")
    print(f"🏃 Training Runs: {len(sample_runs)}")
    
    print(f"\n🧠 CURRENT NETWORK:")
    print("=" * 40)
    print(f"Architecture: {current_status['network_size']}")
    print(f"Status: {'✅ Compiled' if current_status['network_compiled'] else '⚠️ Not Compiled'}")
    if current_status['network_compiled']:
        print(f"Optimizer: {current_status['optimizer']}")
    
    print(f"\n📈 CURRENT DATASET:")
    print("=" * 40)
    print(f"Type: {sample_data_preview['type']}")
    print(f"Samples: {sample_data_preview['samples']:,}")
    print(f"Features: {sample_data_preview['features']}")
    print(f"High Risk Rate: {sample_data_preview['high_risk_rate']}")
    print(f"Generated: {sample_data_preview['timestamp']}")
    
    # Show sample data structure (first few rows)
    print(f"\n📋 SAMPLE DATA PREVIEW (Banking Features):")
    print("=" * 60)
    feature_names = ['age', 'income', 'employment_years', 'debt_to_income', 'credit_score']
    sample_data = {
        'age': [35, 28, 42, 31, 55],
        'income': [75000, 45000, 95000, 52000, 110000],
        'employment_years': [8, 3, 15, 6, 22],
        'debt_to_income': [0.25, 0.55, 0.20, 0.35, 0.15],
        'credit_score': [750, 580, 780, 650, 820],
        'risk_label': [0, 1, 0, 0, 0]  # 0 = Low Risk, 1 = High Risk
    }
    
    df_preview = pd.DataFrame(sample_data)
    print(df_preview.to_string(index=False))
    
    print(f"\n🎯 LATEST TRAINING RESULTS:")
    print("=" * 40)
    print(f"Model: {latest_results['model_type']}")
    print(f"Final Accuracy: {latest_results['final_accuracy']:.1%}")
    print(f"Training Time: {latest_results['training_time']:.1f} seconds")
    print(f"Epochs: {latest_results['epochs']}")
    print(f"Completed: {latest_results['timestamp']}")
    
    print(f"\n📚 TRAINING HISTORY:")
    print("=" * 60)
    runs_df = pd.DataFrame(sample_runs)
    print("Recent Training Runs:")
    print(runs_df[['timestamp', 'dataset_type', 'final_accuracy', 'samples', 'network_size']].to_string(index=False))
    
    # Performance trends
    accuracies = [run['final_accuracy'] for run in sample_runs]
    avg_accuracy = np.mean(accuracies)
    trend = "📈 Improving" if accuracies[-1] > accuracies[0] else "📉 Declining" if accuracies[-1] < accuracies[0] else "➡️ Stable"
    
    print(f"\n📊 PERFORMANCE TRENDS:")
    print("=" * 40)
    print(f"Average Accuracy: {avg_accuracy:.1%}")
    print(f"Latest vs First: {trend}")
    print(f"Best Performance: {max(accuracies):.1%} ({sample_runs[accuracies.index(max(accuracies))]['dataset_type']})")
    print(f"Total Samples Processed: {sum(run['samples'] for run in sample_runs):,}")
    
    print(f"\n💼 BUSINESS IMPACT (Banking Use Case):")
    print("=" * 50)
    banking_accuracy = 0.891  # From banking model
    monthly_applications = 2000
    annual_savings = 23.7  # Million $
    
    print(f"Credit Risk Model Accuracy: {banking_accuracy:.1%}")
    print(f"Monthly Applications: {monthly_applications:,}")
    print(f"Estimated Annual Savings: ${annual_savings}M")
    print(f"ROI: {(annual_savings * 1000000 / 500000):.0f}x (vs $500K implementation cost)")
    
    print(f"\n⚡ QUICK ACTIONS AVAILABLE:")
    print("=" * 40)
    print("🏗️ Create New Network - Start fresh neural network")
    print("📊 Generate Data - Create sample datasets")
    print("🎯 Train Model - Begin training process")
    print("🏦 Banking Demo - Try real-world use case")
    print("📈 Evaluate Results - Analyze performance")
    
    print(f"\n🌐 WEB INTERFACE ACCESS:")
    print("=" * 40)
    print("Dashboard: http://localhost:8501 (Home)")
    print("Network Builder: http://localhost:8501 (🏗️ Create Network)")
    print("Banking Demo: http://localhost:8501 (🏦 Banking Use Case)")
    print("Training: http://localhost:8501 (🎯 Train Model)")
    
    print(f"\n🎉 SUMMARY:")
    print("=" * 60)
    print("The StellarAI home dashboard shows:")
    print("✅ Real-time status of networks, data, and models")
    print("📊 Preview of current datasets with sample data")
    print("🎯 Latest training results and performance metrics")
    print("📈 Historical training runs with trend analysis")
    print("💼 Business impact calculations (banking use case)")
    print("⚡ Quick action buttons for common tasks")
    print("🔍 Visual charts and interactive elements")
    
    print(f"\nAll this information automatically appears on the home page")
    print(f"after you generate data and train models in the web interface!")


if __name__ == "__main__":
    create_sample_dashboard_data()
