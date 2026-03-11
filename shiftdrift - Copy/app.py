import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os

from backend import (
    init_users,
    verify_user,
    register_user,
    load_ml_model,
    predict_drift,
    get_drift_status,
)

# Page configuration
st.set_page_config(
    page_title="Sensor Drift Detection Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional color theme - Dark Mode Purple & Pink
PRIMARY_COLOR = "#8b5cf6"      # Purple
SECONDARY_COLOR = "#ec4899"    # Pink/Magenta
ACCENT_COLOR = "#a78bfa"       # Light Purple
SUCCESS_COLOR = "#10b981"
WARNING_COLOR = "#f59e0b"
DANGER_COLOR = "#ef4444"
BG_COLOR = "#0f172a"           # Very Dark Navy
CARD_BG = "#1e293b"            # Dark Slate
TEXT_COLOR = "#ffffff"         # White
PURPLE_ACCENT = "#0284c7"      # Deep blue

# Custom CSS with modern theme
st.markdown(f"""
    <style>
    /* Hide default Streamlit elements */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    
    /* Main theme - Very Dark Navy Background */
    .stApp {{
        background: #0a0e27;
        color: #ffffff;
    }}
    
    /* Dark sidebar with purple gradient */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0a0e27 0%, #0f172a 50%, #0a0e27 100%);
        box-shadow: 4px 0 30px rgba(139, 92, 246, 0.2);
        padding: 2rem 1.2rem 8rem 1.2rem !important;
    }}
    
    [data-testid="stSidebar"] * {{
        color: #ffffff;
    }}
    
    /* Sidebar navigation buttons - Uniform size and shape */
    [data-testid="stSidebar"] .stButton {{
        width: 100% !important;
        margin: 0.4rem 0 !important;
    }}
    
    [data-testid="stSidebar"] .stButton > button {{
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%) !important;
        border: none !important;
        color: #ffffff !important;
        border-radius: 12px !important;
        padding: 0.875rem 1.25rem !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        width: 100% !important;
        margin: 0 !important;
        box-shadow: 0 4px 15px rgba(236, 72, 153, 0.3) !important;
        text-transform: none !important;
        letter-spacing: 0.3px !important;
        transition: all 0.3s ease !important;
        height: 48px !important;
        min-height: 48px !important;
        max-height: 48px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        line-height: 1.4 !important;
        box-sizing: border-box !important;
    }}
    
    /* Active navigation button (primary type) */
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #ec4899 0%, #6366f1 100%) !important;
        box-shadow: 0 6px 20px rgba(236, 72, 153, 0.5) !important;
        border: 2px solid rgba(255, 255, 255, 0.3) !important;
    }}
    
    /* Secondary buttons (inactive nav + logout) */
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%) !important;
    }}
    
    [data-testid="stSidebar"] .stButton > button:hover {{
        background: linear-gradient(135deg, #a78bfa 0%, #f472b6 100%) !important;
        transform: translateX(4px) !important;
        box-shadow: 0 6px 20px rgba(236, 72, 153, 0.45) !important;
    }}
    
    /* Ensure button containers are uniform */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        width: 100% !important;
    }}
    
    [data-testid="stSidebar"] [data-testid="element-container"] {{
        width: 100% !important;
    }}
    
    /* Remove container boxes - direct sidebar placement */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        background: transparent !important;
        padding: 0 !important;
        border-radius: 0 !important;
        margin: 0 !important;
        border: none !important;
    }}
    
    /* Sidebar navigation styling - no containers */
    [data-testid="stSidebar"] .stMarkdown {{
        margin-bottom: 0.5rem !important;
        margin-top: 0 !important;
    }}
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
        color: #ffffff !important;
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin: 0.5rem 0 !important;
    }}
    
    /* Login/Signup pages - White background - Applied via inline styles in functions */
    
    .main-header {{
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        padding: 3rem 3.5rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 2.5rem;
        box-shadow: 0 12px 48px rgba(236, 72, 153, 0.4);
        border: 2px solid rgba(255, 255, 255, 0.2);
    }}
    .main-header h1 {{ font-size: 2rem; margin: 0.5rem 0; font-weight: 700; }}
    .main-header p {{ margin: 1rem 0 0 0; opacity: 0.95; font-size: 1.05rem; }}
    
    .status-card {{
        padding: 2rem;
        border-radius: 14px;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
        transition: transform 0.3s ease;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.5);
    }}
    
    .status-card:hover {{
        transform: translateY(-5px);
    }}
    
    .healthy {{
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        border: none;
    }}
    
    .warning {{
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
        border: none;
    }}
    
    .critical {{
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        border: none;
    }}
    
    .metric-card {{
        background: rgba(26, 35, 60, 0.6);
        padding: 2rem 2.25rem;
        border-radius: 14px;
        border: 2px solid {PRIMARY_COLOR};
        border-left: 5px solid {PRIMARY_COLOR};
        border-top: 2px solid {SECONDARY_COLOR};
        margin: 1rem 0;
        color: #ffffff;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        transition: all 0.3s ease;
    }}
    
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(236, 72, 153, 0.25);
        background: rgba(42, 58, 82, 0.7);
    }}
    
    .input-card {{
        background: rgba(26, 35, 60, 0.6);
        padding: 2rem;
        border-radius: 14px;
        margin: 1rem 0;
        border: 2px solid #8b5cf6;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        color: #ffffff;
    }}
    
    .output-card {{
        background: rgba(26, 35, 60, 0.6);
        padding: 2rem;
        border-radius: 14px;
        border: 2px solid {PRIMARY_COLOR};
        margin: 1rem 0;
        color: #ffffff;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        transition: all 0.3s ease;
    }}
    
    .output-card:hover {{
        border-color: {SECONDARY_COLOR};
        box-shadow: 0 12px 40px rgba(236, 72, 153, 0.25);
        background: rgba(42, 58, 82, 0.7);
    }}
    
    /* Login/Signup Form Container - Professional White Theme */
    .auth-container {{
        max-width: 480px;
        margin: 3rem auto;
        padding: 3.5rem 3rem;
        background: #ffffff;
        border-radius: 24px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1), 0 0 0 1px rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.2);
    }}
    
    .auth-header {{
        text-align: center;
        margin-bottom: 2.5rem;
    }}
    
    .auth-logo {{
        font-size: 3.5rem;
        margin-bottom: 1rem;
        display: block;
    }}
    
    .auth-title {{
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0.5rem 0;
        background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    
    .auth-subtitle {{
        font-size: 0.95rem;
        color: #64748b;
        margin-top: 0.5rem;
    }}
    
    /* Input fields with icons */
    .input-wrapper {{
        position: relative;
        margin-bottom: 1.5rem;
    }}
    
    .stTextInput>div>div>div {{
        position: relative;
    }}
    
    .stTextInput>div>div>input {{
        background: rgba(26, 26, 46, 0.8) !important;
        color: #ffffff !important;
        border: 1.5px solid {PRIMARY_COLOR} !important;
        border-radius: 8px;
        padding: 0.75rem 1rem 0.75rem 3.5rem !important;
        font-size: 0.95rem;
        width: 100%;
        transition: all 0.3s ease;
    }}
    
    .stTextInput>div>div>input:hover {{
        border-color: {SECONDARY_COLOR} !important;
        background: rgba(34, 36, 53, 0.9) !important;
    }}
    
    .stTextInput>div>div>input:focus {{
        border-color: {SECONDARY_COLOR} !important;
        box-shadow: 0 0 0 3px rgba(236, 72, 153, 0.25) !important;
        outline: none;
        background: rgba(34, 36, 53, 0.9) !important;
    }}
    
    .stTextInput>div>div>input::placeholder {{
        color: #64748b !important;
    }}
    
    .stTextInput>div>div>input::placeholder {{
        color: #94a3b8;
    }}
    
    /* Add icon before input using CSS */
    .stTextInput>div>div>input[placeholder*="Username"]::before,
    .stTextInput>div>div>input[placeholder*="Name"]::before {{
        content: "👤";
        position: absolute;
        left: 15px;
        color: {PURPLE_ACCENT};
    }}
    
    .stTextInput>div>div>input[placeholder*="E-mail"]::before,
    .stTextInput>div>div>input[placeholder*="Email"]::before {{
        content: "📧";
        position: absolute;
        left: 15px;
        color: {PURPLE_ACCENT};
    }}
    
    .stTextInput>div>div>input[type="password"]::before {{
        content: "🔒";
        position: absolute;
        left: 15px;
        color: {PURPLE_ACCENT};
    }}
    
    /* Checkbox styling */
    .stCheckbox {{
        margin: 1.5rem 0;
    }}
    
    .stCheckbox>label {{
        color: #ffffff !important;
        font-size: 0.9rem;
    }}
     
    /* Make checkbox purple when checked */
    .stCheckbox input[type="checkbox"] {{
        accent-color: {PRIMARY_COLOR};
        width: 18px;
        height: 18px;
        margin-right: 8px;
    }}
    
    .terms-highlight {{
        color: {PRIMARY_COLOR};
        font-weight: 600;
        text-decoration: none;
    }}
    
    .terms-highlight:hover {{
        color: {SECONDARY_COLOR};
        text-decoration: underline;
    }}
    
    /* Professional gradient button matching dashboard */
    .stButton>button {{
        background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.85rem 2rem;
        font-weight: 700;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 1.5rem;
        box-shadow: 0 8px 24px rgba(236, 72, 153, 0.35);
    }}
    
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 12px 32px rgba(236, 72, 153, 0.45);
        background: linear-gradient(135deg, #a78bfa 0%, #f472b6 100%);
    }}
    
    /* Link text */
    .auth-link {{
        text-align: center;
        margin-top: 2rem;
        color: #ffffff;
        font-size: 0.95rem;
    }}
    
    .auth-link a {{
        color: {PRIMARY_COLOR};
        text-decoration: none;
        font-weight: 600;
        transition: all 0.3s ease;
    }}
    
    .auth-link a:hover {{
        color: {SECONDARY_COLOR};
        text-decoration: underline;
    }}
    
    /* Input icon styling */
    .input-icon-wrapper {{
        position: absolute;
        left: 15px;
        top: 50%;
        transform: translateY(-50%);
        color: {PRIMARY_COLOR};
        font-size: 1.3rem;
        z-index: 2;
        pointer-events: none;
    }}
    
    h1, h2, h3 {{
        color: {TEXT_COLOR};
    }}
    
    /* Dashboard pages - keep dark theme */
    .dashboard-page {{
        background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%);
    }}
    
    .sidebar .sidebar-content {{
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }}
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'Login'
if 'users' not in st.session_state:
    st.session_state.users = {}
if 'input_data' not in st.session_state:
    st.session_state.input_data = {}

init_users(st.session_state)

# Navigation pages
PAGES = {
    'Dashboard': '🏠 Dashboard',
    'Drift Analysis': '📊 Sensor Input & Drift Analysis',
    'Real-Time Status': '🟢 Real-Time Status',
    'Historical Reports': '📅 Historical Reports',
    'Admin Panel': '⚙️ Admin Panel'
}

@st.cache_resource
def _cached_load_ml_model():
    """Cached wrapper for backend load_ml_model."""
    return load_ml_model()

# Login Page
def login_page():
    st.markdown("""
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stAppViewContainer"] > div, .main .block-container {{
            background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%) !important;
        }}
        .main .block-container {{
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            background: transparent !important;
        }}
        .stApp {{
            background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%) !important;
        }}
        [data-testid="stVerticalBlock"] {{
            background: transparent !important;
        }}
        [data-testid="element-container"] {{
            background: transparent !important;
        }}
        [data-testid="stHorizontalBlock"] {{
            background: transparent !important;
        }}
        [data-testid="column"] {{
            background: transparent !important;
        }}
        [data-testid="column"] > div {{
            background: transparent !important;
        }}
        [data-testid="column"] > div > div {{
            background: transparent !important;
        }}
        .stMarkdown {{
            background: transparent !important;
        }}
        div[data-testid="stMarkdownContainer"] {{
            background: transparent !important;
        }}
        .stColumn {{
            background: transparent !important;
        }}
        /* Target Streamlit's main content area */
        section[data-testid="stAppViewContainer"] {{
            background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%) !important;
        }}
        section[data-testid="stAppViewContainer"] > div {{
            background: transparent !important;
        }}
        section[data-testid="stAppViewContainer"] > div > div {{
            background: transparent !important;
        }}
        /* Remove white boxes completely */
        div[style*="background-color: rgb(255, 255, 255)"],
        div[style*="background-color: white"],
        div[style*="background: rgb(255, 255, 255)"],
        div[style*="background: white"] {{
            display: none !important;
        }}
        /* Hide empty containers */
        .main .block-container > div:first-child:empty,
        [data-testid="stVerticalBlock"]:first-child > div:first-child:empty {{
            display: none !important;
            height: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
        }}
        .auth-container {{
            max-width: 420px;
            margin: 5rem auto;
            padding: 3rem;
            background: #1e293b;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.4), 0 0 0 1px rgba(124, 58, 237, 0.2);
            border: 1px solid rgba(124, 58, 237, 0.3);
        }}
        .auth-header {{
            text-align: center;
            margin-bottom: 2.5rem;
        }}
        .auth-logo {{
            font-size: 3.5rem;
            margin-bottom: 1rem;
            display: block;
        }}
        .auth-title {{
            font-size: 2rem;
            font-weight: 800;
            color: #f1f5f9;
            margin: 0;
            background: linear-gradient(135deg, #3b82f6 0%, #a855f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        .auth-subtitle {{
            font-size: 0.9rem;
            color: #cbd5e1;
            margin-top: 0.5rem;
            font-weight: 500;
        }}
        .stTextInput>div>div>input {{
            background: #334155;
            color: #f1f5f9;
            border: 1.5px solid #475569;
            border-radius: 12px;
            padding: 0.85rem 1rem !important;
            font-size: 0.95rem;
        }}
        .stTextInput>div>div>input:hover {{
            border-color: #7c3aed;
            background: #3f4656;
        }}
        .stTextInput>div>div>input:focus {{
            border-color: #a855f7;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.2);
        }}
        .stButton>button {{
            background: linear-gradient(135deg, #1e3a8a 0%, #7c3aed 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.85rem 1.5rem;
            font-weight: 600;
            font-size: 0.95rem;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4);
        }}
        .stButton>button:hover {{
            box-shadow: 0 6px 25px rgba(124, 58, 237, 0.6);
            transform: translateY(-2px);
        }}
        .demo-box {{
            text-align: center;
            margin-top: 2rem;
            padding: 1.2rem;
            background: linear-gradient(135deg, #1e3a8a 0%, #334155 100%);
            border-radius: 12px;
            border: 1px solid rgba(124, 58, 237, 0.3);
            color: #cbd5e1;
        }}
        </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        # Add Sensor Drift box at the top
        st.markdown("""
            <div style="background: #ec4899; border-radius: 12px; padding: 1.5rem; text-align: center; margin-bottom: 2rem; color: white; font-size: 1.5rem; font-weight: 700;">
                Sensor Drift
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="auth-container">
        """, unsafe_allow_html=True)
        
        username = st.text_input("Username or Email", key="login_username", placeholder="Enter username or email")
        password = st.text_input("Password", type="password", key="login_password", placeholder="Enter your password")
        
        # Login button
        if st.button("🚀 SIGN IN", use_container_width=True, key="login_btn"):
            ok, login_key, err = verify_user(st.session_state, username or "", password or "")
            if ok:
                st.session_state.authenticated = True
                st.session_state.current_page = "Dashboard"
                st.session_state.username = login_key
                st.rerun()
            else:
                st.error(f"❌ {err}")
        
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("📝 Sign Up", use_container_width=True, key="goto_signup"):
                st.session_state.current_page = "Signup"
                st.rerun()
        with col_b:
            if st.button("🔄 Forgot Password", use_container_width=True):
                st.info("Contact admin for password reset")
        
        # Demo credentials
        st.markdown("""
            <div class="demo-box">
                <p style="margin: 0; font-weight: 600; color: #0c4a6e;">Demo Accounts</p>
                <p style="margin: 0.5rem 0 0 0; font-size: 0.85rem; color: #475569;">
                    👤 admin / admin123<br>
                    👤 user / user123<br>
                    👤 niveda01 / niveda01
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

# Signup Page
def signup_page():
    st.markdown("""
        <style>
        .auth-header {{
            text-align: center;
            margin-bottom: 2.5rem;
            margin-top: 2rem;
        }}
        .auth-logo {{
            font-size: 3.5rem;
            margin-bottom: 1rem;
            display: block;
        }}
        .auth-title {{
            font-size: 2rem;
            font-weight: 800;
            color: #f1f5f9;
            margin: 0;
            background: linear-gradient(135deg, #3b82f6 0%, #a855f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        .auth-subtitle {{
            font-size: 0.9rem;
            color: #cbd5e1;
            margin-top: 0.5rem;
            font-weight: 500;
        }}
        .stTextInput>div>div>input {{
            background: #334155;
            color: #f1f5f9;
            border: 1.5px solid #475569;
            border-radius: 12px;
            padding: 0.85rem 1rem !important;
            font-size: 0.95rem;
        }}
        .stTextInput>div>div>input:hover {{
            border-color: #7c3aed;
            background: #3f4656;
        }}
        .stTextInput>div>div>input:focus {{
            border-color: #a855f7;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.2);
        }}
        .stButton>button {{
            background: linear-gradient(135deg, #1e3a8a 0%, #7c3aed 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.85rem 1.5rem;
            font-weight: 600;
            font-size: 0.95rem;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4);
        }}
        .stButton>button:hover {{
            box-shadow: 0 6px 25px rgba(124, 58, 237, 0.6);
            transform: translateY(-2px);
        }}
        .stCheckbox>label {{
            color: #cbd5e1;
            font-size: 0.9rem;
        }}
        .stCheckbox input[type="checkbox"] {{
            accent-color: #7c3aed;
        }}
        .feature-list {{
            margin-top: 1.5rem;
            padding: 1.2rem;
            background: linear-gradient(135deg, #1e3a8a 0%, #334155 100%);
            border-radius: 12px;
            border: 1px solid rgba(124, 58, 237, 0.3);
            font-size: 0.85rem;
            color: #cbd5e1;
        }}
        </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        # Add Sensor Drift box at the top
        st.markdown("""
            <div style="background: #ec4899; border-radius: 12px; padding: 1.5rem; text-align: center; margin-bottom: 2rem; color: white; font-size: 1.5rem; font-weight: 700;">
                Sensor Drift
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="auth-header">
                <span class="auth-logo">✨</span>
                <h1 class="auth-title">Create Account</h1>
                <p class="auth-subtitle">Join our Drift Detection Community</p>
            </div>
        """, unsafe_allow_html=True)
        
        name = st.text_input("Full Name", key="signup_name", placeholder="Enter your full name")
        email = st.text_input("Email Address", key="signup_email", placeholder="your.email@example.com")
        new_password = st.text_input("Password", type="password", key="signup_password", placeholder="Create a strong password")
        
        # Terms and conditions checkbox
        terms_accepted = st.checkbox("I agree to Terms of Service & Privacy Policy", key="terms_checkbox")
        
        # Create Account button
        if st.button("✨ CREATE ACCOUNT", use_container_width=True, key="signup_btn"):
            ok, err = register_user(
                st.session_state, name or "", email or "", new_password or "", bool(terms_accepted)
            )
            if ok:
                st.success("✅ Account created successfully! Redirecting to login...")
                st.session_state.current_page = "Login"
                st.rerun()
            else:
                st.error(f"❌ {err}")
        
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🔙 Back to Login", use_container_width=True, key="goto_login"):
                st.session_state.current_page = 'Login'
                st.rerun()
        with col_b:
            if st.button("ℹ️ Need Help", use_container_width=True):
                st.info("Contact support@example.com for assistance")
        
        # Features highlight
        st.markdown("""
            <div class="feature-list">
                <p style="margin: 0; font-weight: 600;">Why Join Us?</p>
                <ul style="margin: 0.5rem 0 0 0; padding-left: 1.2rem;">
                    <li>Real-time drift detection</li>
                    <li>Advanced analytics & insights</li>
                    <li>24/7 monitoring & alerts</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

# Sidebar Navigation
def render_sidebar():
    with st.sidebar:
        # Dashboard Welcome in pink box
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%); border-radius: 12px; padding: 1.5rem; text-align: center; margin-bottom: 1.5rem; box-shadow: 0 4px 15px rgba(236, 72, 153, 0.3);">
                <h2 style="color: white; margin: 0; font-size: 1.5rem; font-weight: 700;">🏥 Dashboard</h2>
                <p style="color: white; margin: 0.5rem 0 0 0; font-size: 0.9rem; font-weight: 500;">Welcome, {st.session_state.get('username', 'User')}</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 📋 Navigation")
        
        # Navigation buttons - all uniform, no containers
        for page_key, page_name in PAGES.items():
            is_active = st.session_state.current_page == page_key
            button_type = "primary" if is_active else "secondary"
            
            if st.button(page_name, key=f"nav_{page_key}", use_container_width=True, type=button_type):
                st.session_state.current_page = page_key
                st.rerun()
        
        st.divider()
        
        # Simple status - no container box
        st.markdown(f"""
            <div style="text-align: center; color: #94a3b8; padding: 0.5rem 0; font-size: 0.8rem; margin: 1rem 0;">
                <p style="margin: 0.25rem 0;">🟢 System Operational</p>
                <p style="margin: 0.25rem 0;">{datetime.now().strftime('%H:%M:%S')}</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Logout button - same style as nav buttons
        if st.button("🚪 Logout", use_container_width=True, type="secondary"):
            st.session_state.authenticated = False
            st.session_state.current_page = 'Login'
            st.rerun()

# Dashboard Page - Project overview
def dashboard_page():
    st.markdown("""
        <div class="main-header">
            <h1>🏥 Sensor Drift Detection Dashboard</h1>
            <p>Healthcare Temperature Sensor Monitoring & Anomaly Detection</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Purpose, Model, Output — above
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Purpose", "Drift detection", "Healthcare sensors")
    with col2:
        st.metric("Model", "Isolation Forest", "Anomaly scoring")
    with col3:
        st.metric("Output", "Status + recommendation", "Recalibration alerts")
    
    st.markdown("")
    
    # Project Overview & Technical Details — below
    r1c1, r1c2 = st.columns([1, 1])
    with r1c1:
        st.markdown("""
            <div class="metric-card" style="margin-bottom: 1.25rem;">
                <h3 style="margin-top: 0;">📌 Project Overview</h3>
                <p style="color: #94a3b8; line-height: 1.65;">
                    Monitors <strong>temperature sensor drift</strong> in healthcare (ICU, wards, OT).
                    Uses real-time sensor and reference temperatures, calculates drift, classifies severity,
                    and surfaces actionable recommendations.
                </p>
            </div>
        """, unsafe_allow_html=True)
    with r1c2:
        st.markdown("""
            <div class="metric-card" style="margin-bottom: 1.25rem;">
                <h3 style="margin-top: 0;">🔬 Technical Details</h3>
                <ul style="color: #94a3b8; margin: 0; padding-left: 1.25rem; line-height: 1.8;">
                    <li><strong>Drift:</strong> Measured − Reference temperature</li>
                    <li><strong>ML:</strong> Isolation Forest (anomaly detection)</li>
                    <li>🟢 Normal ≤±0.2°C · 🟡 Warning ±0.2–0.5°C · 🔴 Critical >±0.5°C</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### 🚀 Quick actions")
    st.markdown("")
    btn1, btn2, _ = st.columns([1, 1, 2])
    with btn1:
        if st.button("📊 Sensor Input & Drift Analysis", use_container_width=True, type="primary"):
            st.session_state.current_page = "Drift Analysis"
            st.rerun()
    with btn2:
        if st.button("🟢 Real-Time Status", use_container_width=True):
            st.session_state.current_page = "Real-Time Status"
            st.rerun()


# Drift Analysis Page - Input form + Results
def drift_analysis_page():
    st.markdown("""
        <div class="main-header">
            <h1>📊 Sensor Input & Drift Analysis</h1>
            <p>Enter sensor data → View drift results</p>
        </div>
    """, unsafe_allow_html=True)
    
    model, scaler, label_encoder, error_msg = _cached_load_ml_model()
    
    if model is None:
        if error_msg:
            st.error(f"⚠️ {error_msg}")
        else:
            st.error("⚠️ ML Model not found. Ensure model files or preprocessed_sensor_data.csv exist.")
        return
    
    if error_msg and ("retrain" in error_msg.lower() or "fallback" in error_msg.lower() or "trained from" in error_msg.lower()):
        st.info(f"ℹ️ {error_msg}")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
            <div class="input-card">
                <h2 style="color: white; margin-bottom: 1.5rem;">📥 Input Sensor Data</h2>
        """, unsafe_allow_html=True)
        
        sensor_id = st.text_input("🔹 Sensor ID", value="TS_001", key="input_sensor_id", 
                                 help="e.g. TS_001, TS_1023")
        measured_temp = st.number_input("🔹 Measured Temperature (°C)", value=37.4, min_value=20.0, max_value=45.0, step=0.1, key="input_measured_temp")
        reference_temp = st.number_input("🔹 Reference/Expected Temperature (°C)", value=36.9, min_value=20.0, max_value=45.0, step=0.1, key="input_reference_temp")
        
        st.markdown("### 📊 Context (Optional)")
        ambient_temp = st.number_input("🌡️ Ambient (°C)", value=28.0, min_value=15.0, max_value=40.0, step=0.1, key="input_ambient_temp")
        humidity = st.number_input("💧 Humidity (%)", value=65.0, min_value=0.0, max_value=100.0, step=1.0, key="input_humidity")
        sensor_age = st.number_input("📅 Sensor Age (days)", value=180, min_value=0, max_value=3650, step=1, key="input_sensor_age")
        last_calibration = st.number_input("🔧 Days Since Calibration", value=120, min_value=0, max_value=365, step=1, key="input_last_calibration")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        if st.button("🔍 Analyze Drift", use_container_width=True, type="primary", key="btn_analyze"):
            st.session_state.input_data = {
                'sensor_id': sensor_id, 'temperature_C': measured_temp, 'reference_temp': reference_temp,
                'ambient_temp': ambient_temp, 'humidity': humidity, 'sensor_age': sensor_age, 'last_calibration': last_calibration
            }
            st.session_state.prediction_made = True
            st.rerun()
    
    with col2:
        st.markdown("""
            <div class="output-card">
                <h2 style="color: white; margin-bottom: 1.5rem;">📤 Drift Analysis Results</h2>
        """, unsafe_allow_html=True)
        
        if st.session_state.get('prediction_made'):
            user_input = st.session_state.input_data
            result = predict_drift(user_input, model, scaler, label_encoder)
            if result:
                actual_drift = result['actual_drift']
                anomaly_score = result['anomaly_score']
                drift_detected = result['drift_detected']
                status_emoji, status_class, recommendation = get_drift_status(actual_drift, anomaly_score)
                drift_direction = "↑" if actual_drift > 0 else "↓" if actual_drift < 0 else "→"
                drift_color = DANGER_COLOR if abs(actual_drift) > 0.5 else WARNING_COLOR if abs(actual_drift) > 0.2 else SUCCESS_COLOR
                
                st.markdown(f"""
                    <div style="text-align: center; padding: 1.5rem; background: rgba(99, 102, 241, 0.1); border-radius: 15px; margin: 1rem 0;">
                        <h3 style="color: {drift_color}; margin: 0; font-size: 2rem;">{drift_direction} {abs(actual_drift):.2f}°C</h3>
                        <p style="color: #94a3b8; margin: 0.5rem 0 0 0;">Current Drift</p>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                    <div class="status-card {status_class}">
                        <h2 style="margin: 0; font-size: 1.5rem;">{status_emoji} {status_class.upper()}</h2>
                        <p style="margin: 0.5rem 0 0 0; font-size: 1rem;">{recommendation}</p>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown("### 📊 Analysis Details")
                ca, cb = st.columns(2)
                with ca:
                    st.metric("Measured Temp", f"{result['measured_temp']:.2f}°C")
                    st.metric("Reference Temp", f"{result['reference_temp']:.2f}°C")
                with cb:
                    st.metric("Anomaly Score", f"{anomaly_score:.3f}")
                    st.metric("ML Prediction", "Drift Detected" if drift_detected else "Normal")
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta", value=abs(actual_drift), domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Drift Severity", 'font': {'color': 'white'}}, delta={'reference': 0.2},
                    gauge={'axis': {'range': [None, 1], 'tickcolor': 'white'}, 'bar': {'color': PRIMARY_COLOR},
                           'steps': [{'range': [0, 0.2], 'color': SUCCESS_COLOR}, {'range': [0.2, 0.5], 'color': WARNING_COLOR}, {'range': [0.5, 1], 'color': DANGER_COLOR}],
                           'threshold': {'line': {'color': DANGER_COLOR, 'width': 4}, 'thickness': 0.75, 'value': 0.5}}))
                fig_gauge.update_layout(height=250, paper_bgcolor='rgba(0,0,0,0)', font_color='white')
                st.plotly_chart(fig_gauge, use_container_width=True)
                rec_text = '⚠️ Monitor closely and schedule calibration soon.' if status_class == 'warning' else '🚨 Immediate recalibration required.' if status_class == 'critical' else '✅ Sensor normal. Continue monitoring.'
                st.markdown(f"""
                    <div class="metric-card">
                        <h4>💡 Recommendation</h4>
                        <p><strong>{recommendation}</strong></p>
                        <p style="margin-top: 0.5rem; color: #94a3b8;">{rec_text}</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("Prediction failed. Check inputs and try again.")
        else:
            st.info("👆 Enter sensor data on the left and click **Analyze Drift** to see results here.")
        st.markdown("</div>", unsafe_allow_html=True)

# Real-Time Status Page
def realtime_status_page():
    st.markdown("""
        <div class="main-header">
            <h1>🟢 Real-Time Sensor Health Status</h1>
        </div>
    """, unsafe_allow_html=True)
    
    # Simulate real-time data
    if 'prediction_made' in st.session_state and st.session_state.prediction_made:
        user_input = st.session_state.input_data
        model, scaler, label_encoder, error_msg = _cached_load_ml_model()
        
        if model:
            result = predict_drift(user_input, model, scaler, label_encoder)
            if result:
                actual_drift = result['actual_drift']
                status_emoji, status_class, recommendation = get_drift_status(actual_drift, result['anomaly_score'])
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Current Temperature", f"{result['measured_temp']:.2f}°C")
                
                with col2:
                    st.markdown(f"""
                        <div class="status-card {status_class}">
                            <h2>{status_emoji} {status_class.upper()}</h2>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.metric("Drift Value", f"{actual_drift:+.2f}°C")
                
                with col4:
                    st.metric("Anomaly Score", f"{result['anomaly_score']:.3f}")
    else:
        st.info("👆 Run **Sensor Input & Drift Analysis** first, then check status here.")

# Historical Reports Page
def historical_reports_page():
    st.markdown("""
        <div class="main-header">
            <h1>📅 Historical Drift Reports</h1>
        </div>
    """, unsafe_allow_html=True)
    
    # Generate mock historical data
    dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
    np.random.seed(42)
    historical_drift = np.random.normal(0.1, 0.3, 30)
    historical_drift = np.clip(historical_drift, -1, 1)
    
    df_historical = pd.DataFrame({
        'Date': dates,
        'Drift (°C)': historical_drift,
        'Status': ['🟢' if abs(d) <= 0.2 else '🟡' if abs(d) <= 0.5 else '🔴' for d in historical_drift]
    })
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_events = len(df_historical[df_historical['Drift (°C)'].abs() > 0.2])
    critical_events = len(df_historical[df_historical['Drift (°C)'].abs() > 0.5])
    
    with col1:
        st.metric("Total Drift Events (30 days)", total_events)
    
    with col2:
        st.metric("Critical Events", critical_events)
    
    with col3:
        st.metric("Days Since Calibration", 45)
    
    with col4:
        reliability = max(0, 100 - (total_events / len(df_historical) * 100))
        st.metric("Sensor Reliability", f"{reliability:.1f}%")
    
    # Chart
    fig = px.line(df_historical, x='Date', y='Drift (°C)', 
                  title="Historical Drift Trend (Last 30 Days)",
                  color_discrete_sequence=[PRIMARY_COLOR])
    fig.add_hline(y=0.2, line_dash="dash", line_color=SUCCESS_COLOR, annotation_text="Normal Threshold")
    fig.add_hline(y=0.5, line_dash="dash", line_color=WARNING_COLOR, annotation_text="Warning Threshold")
    fig.add_hline(y=-0.2, line_dash="dash", line_color=SUCCESS_COLOR)
    fig.add_hline(y=-0.5, line_dash="dash", line_color=WARNING_COLOR)
    fig.update_layout(height=400, template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)
    
    st.dataframe(df_historical, use_container_width=True, hide_index=True)

# Admin Panel Page
def admin_panel_page():
    st.markdown("""
        <div class="main-header">
            <h1>⚙️ Admin / Maintenance Panel</h1>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔄 Recalibration Recommendations")
        st.markdown("""
        <div class="metric-card">
            <h4>Recommended Actions</h4>
            <ul>
                <li>Sensor TS_001: Recalibration due in 5 days</li>
                <li>Sensor TS_102: Monitor closely</li>
                <li>Sensor TS_203: Immediate recalibration required</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("📊 System Statistics")
        st.metric("Total Sensors", "12")
        st.metric("Active Sensors", "11")
        st.metric("Sensors Needing Calibration", "3")
    
    with col2:
        st.subheader("🔮 Sensor Replacement Prediction")
        sensor_age = 850
        predicted_failure = sensor_age + 150
        
        st.metric("Sensor Age", f"{sensor_age} days")
        st.metric("Predicted Failure", f"{predicted_failure} days", delta=f"{predicted_failure - sensor_age} days remaining")
        
        if predicted_failure - sensor_age < 180:
            st.error("⚠️ Consider replacement planning")
        else:
            st.success("✅ Sensor in good condition")
        
        st.subheader("📅 Maintenance Schedule")
        maintenance_df = pd.DataFrame({
            'Sensor': ['TS_001', 'TS_102', 'TS_203', 'TS_304'],
            'Last Calibration': ['45 days ago', '30 days ago', '60 days ago', '20 days ago'],
            'Next Due': ['5 days', '20 days', 'Overdue', '10 days'],
            'Status': ['⚠️ Due Soon', '✅ OK', '🚨 Overdue', '✅ OK']
        })
        st.dataframe(maintenance_df, use_container_width=True, hide_index=True)

# Global CSS Injection - Fixes white box issue
def inject_global_css():
    st.markdown("""
        <style>
        /* REMOVE TOP WHITE BOX COMPLETELY */
        .block-container {
            padding-top: 0rem !important;
        }

        /* Hide any empty first container */
        .block-container > div:first-child:empty {
            display: none !important;
            height: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
        }

        /* Hide white boxes completely */
        div[style*="background-color: rgb(255, 255, 255)"],
        div[style*="background-color: white"],
        div[style*="background: rgb(255, 255, 255)"],
        div[style*="background: white"] {
            display: none !important;
        }

        /* Hide empty Streamlit containers */
        [data-testid="stVerticalBlock"]:empty,
        [data-testid="stHorizontalBlock"]:empty,
        [data-testid="stVerticalBlock"] > div:first-child:empty {
            display: none !important;
            height: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
        }

        /* Force dark background everywhere */
        html, body, .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%) !important;
        }

        /* Remove white Streamlit cards */
        div[data-testid="stVerticalBlock"],
        div[data-testid="stHorizontalBlock"],
        div[data-testid="column"] {
            background: transparent !important;
        }
        </style>
    """, unsafe_allow_html=True)

# Main App Logic
def main():
    inject_global_css()  # 👈 THIS LINE FIXES THE WHITE BOX
    
    if not st.session_state.authenticated:
        if st.session_state.current_page == 'Signup':
            signup_page()
        else:
            login_page()
    else:
        render_sidebar()
        
        # Route to appropriate page
        page = st.session_state.current_page
        
        if page == 'Dashboard':
            dashboard_page()
        elif page == 'Drift Analysis':
            drift_analysis_page()
        elif page == 'Real-Time Status':
            realtime_status_page()
        elif page == 'Historical Reports':
            historical_reports_page()
        elif page == 'Admin Panel':
            admin_panel_page()

if __name__ == "__main__":
    main()
