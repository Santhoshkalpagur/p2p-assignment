"""
styles.py - Custom CSS and styling for the dashboard.
"""

import streamlit as st


def inject_custom_css():
    """Injects high-contrast modern dark dashboard CSS."""
    st.markdown(
        """
        <style>
        .main {
            background-color: #0d1117;
            color: #c9d1d9;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }

        .dashboard-header {
            background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
        }

        .dashboard-title {
            font-size: 26px;
            font-weight: 700;
            color: #58a6ff;
            margin: 0 0 6px 0;
            letter-spacing: -0.5px;
        }

        .dashboard-subtitle {
            font-size: 14px;
            color: #8b949e;
            margin: 0;
        }

        .status-badge-active {
            display: inline-block;
            background-color: rgba(46, 160, 67, 0.2);
            color: #3fb950;
            border: 1px solid #2ea043;
            border-radius: 20px;
            padding: 4px 14px;
            font-size: 13px;
            font-weight: 600;
        }

        .status-badge-inactive {
            display: inline-block;
            background-color: rgba(248, 81, 73, 0.15);
            color: #f85149;
            border: 1px solid #da3633;
            border-radius: 20px;
            padding: 4px 14px;
            font-size: 13px;
            font-weight: 600;
        }

        .info-card {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 16px;
            margin-bottom: 16px;
        }

        .target-tag-monitored {
            color: #58a6ff;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
