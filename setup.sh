mkdir -p ~/.streamlit/

cat > ~/.streamlit/config.toml <<EOF
[server]
port = ${PORT:-8501}
enableCORS = false
headless = true
EOF
