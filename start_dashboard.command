#!/bin/bash
# Double-click to start the Student Risk Dashboard (weeks 11-12).
# It opens in the browser at http://localhost:8501. Close this window to stop it.
cd "$(dirname "$0")"
# Skip Streamlit's one-time "Email:" question
if [ ! -f "$HOME/.streamlit/credentials.toml" ]; then
    mkdir -p "$HOME/.streamlit"
    printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
fi
if [ -x /opt/anaconda3/bin/streamlit ]; then
    /opt/anaconda3/bin/streamlit run app/streamlit_app.py --browser.gatherUsageStats false
else
    python3 -m streamlit run app/streamlit_app.py --browser.gatherUsageStats false
fi
