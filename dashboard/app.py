
import streamlit as st
import pandas as pd
import plotly.express as px

from fl.data import load_mnist
from fl.federated import run_federated_training


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="FedLab | Analytics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM STYLING
# =====================================================



# ---------------- CUSTOM STYLING ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --mint: #88BDBC;
    --teal: #254E58;
    --deep: #112D32;
    --brown: #4F4A41;
    --stone: #6E6658;
    --paper: #F3F4EF;
    --white: #FFFFFF;
}

/* Main background */
.stApp {
    background: var(--paper);
    color: var(--deep);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--deep);
    border-right: 3px solid var(--mint);
}

section[data-testid="stSidebar"] * {
    color: var(--paper);
}

section[data-testid="stSidebar"] h1 {
    font-family: 'DM Serif Display', serif !important;
    color: var(--mint) !important;
    font-size: 2rem !important;
}

/* Editorial typography */
h1 {
    font-family: 'DM Serif Display', serif !important;
    font-size: 3.2rem !important;
    font-weight: 400 !important;
    color: var(--deep) !important;
    letter-spacing: -1px;
}

h2 {
    font-family: 'DM Serif Display', serif !important;
    font-size: 2.15rem !important;
    font-weight: 400 !important;
    color: var(--teal) !important;
}

h3 {
    font-family: 'Manrope', sans-serif !important;
    font-size: 1.2rem !important;
    font-weight: 800 !important;
    color: var(--brown) !important;
    letter-spacing: -0.4px;
}

p, label, span {
    font-family: 'DM Sans', sans-serif;
}

/* Metrics */
[data-testid="stMetric"] {
    background: var(--white);
    padding: 20px;
    border-radius: 4px 16px 16px 16px;
    border-left: 4px solid var(--mint);
    box-shadow: 0 4px 15px rgba(17,45,50,0.06);
}

[data-testid="stMetricLabel"] {
    color: var(--stone) !important;
    font-family: 'Manrope', sans-serif;
    font-size: 0.72rem !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
    text-transform: uppercase;
}

[data-testid="stMetricValue"] {
    color: var(--deep) !important;
    font-family: 'DM Serif Display', serif !important;
    font-size: 2.2rem !important;
}

/* Buttons */
.stButton > button {
    background: var(--teal);
    color: white;
    border: 1px solid var(--teal);
    border-radius: 4px 12px 12px 12px;
    padding: 0.7rem 1.3rem;
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: var(--brown);
    border-color: var(--brown);
    color: white;
}

/* Inputs */
.stSelectbox div[data-baseweb="select"],
.stNumberInput input,
.stTextInput input {
    background: white;
    border-radius: 8px;
    border-color: #C5D3CD;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--white);
    border-radius: 12px;
    border: 1px solid #D8DFD8;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    color: var(--stone);
}

.stTabs [aria-selected="true"] {
    color: var(--teal) !important;
    border-bottom-color: var(--brown) !important;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #D8DFD8;
    border-radius: 10px;
    overflow: hidden;
}

/* Dividers */
hr {
    border-color: #C9D5CE;
}

/* Progress */
.stProgress > div > div > div > div {
    background-color: var(--mint);
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 8px;
}

/* Hide Streamlit branding */
#MainMenu, footer {
    visibility: hidden;
}


/* Strong typography overrides */

@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Space+Grotesk:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2 {
    font-family: 'DM Serif Display', serif !important;
    letter-spacing: -1.5px !important;
    line-height: 1.05 !important;
}

[data-testid="stMarkdownContainer"] h1 {
    font-size: 3.8rem !important;
}

[data-testid="stMarkdownContainer"] h2 {
    font-size: 2.5rem !important;
}

[data-testid="stMarkdownContainer"] h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.7px !important;
}

[data-testid="stAppViewContainer"] {
    font-family: 'Space Grotesk', sans-serif !important;
}

[data-testid="stMetricValue"] {
    font-family: 'DM Serif Display', serif !important;
    font-size: 2.6rem !important;
}

[data-testid="stCaptionContainer"] {
    font-family: 'DM Mono', monospace !important;
    letter-spacing: 0.2px;
}


</style>
""", unsafe_allow_html=True)



# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">Fed<span>Lab.</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="muted">FEDERATED LEARNING PLATFORM</p>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Playground",
            "Overview",
            "Data Distribution",
            "Model Comparison",
            "Training Analysis",
            "Experiment History",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**PROJECT STATUS**")

    st.markdown(
        '<p style="color:#2DD4BF;font-size:13px;">● Experiments completed</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="muted">MNIST · CNN · FedAvg<br>5 simulated clients</p>',
        unsafe_allow_html=True
    )


# =====================================================
# EXPERIMENT DATA
# =====================================================

results = pd.DataFrame({
    "Approach": [
        "Centralized",
        "Federated IID",
        "Federated Non-IID"
    ],
    "Test Accuracy": [97.67, 93.58, 72.11]
})

# Store experiment history during the current session
if "experiment_history" not in st.session_state:
    st.session_state["experiment_history"] = []

if "latest_history" not in st.session_state:
    st.session_state["latest_history"] = None


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="section-label">EXPERIMENT ANALYTICS / 2026</div>',
    unsafe_allow_html=True
)

st.title(page)

st.markdown(
    '<p class="muted">Monitor, analyze and compare centralized and federated learning performance.</p>',
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)


# =====================================================
# PLAYGROUND
# =====================================================

if page == "Playground":

    st.markdown(
        '<div class="section-label">CONFIGURE YOUR EXPERIMENT</div>',
        unsafe_allow_html=True
    )

   
    st.markdown("""
        <div style="background:#112D32;
                    padding:38px 42px;
                    border-radius:4px 22px 22px 22px;
                    margin-bottom:32px;
                    border-bottom:5px solid #88BDBC;">

        <div style="color:#88BDBC;
                    font-family:'DM Mono',monospace;
                    font-size:11px;
                    letter-spacing:3px;
                    margin-bottom:18px;">
        FEDLAB / EXPERIMENT STUDIO / 2026
        </div>

        <div style="color:#F3F4EF;
                    font-family:'DM Serif Display',serif;
                    font-size:54px;
                    line-height:1.05;">
        Train. Aggregate.<br>
        <span style="color:#88BDBC;">Understand.</span>
        </div>

        <div style="color:#B8CECA;
                    font-family:'Space Grotesk',sans-serif;
                    font-size:14px;
                    margin-top:18px;">
        Configure and investigate federated learning across
        simulated distributed clients.
        </div>

        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        partition_type = st.selectbox(
            "Data distribution",
            ["iid", "non_iid"],
            format_func=lambda x: "IID" if x == "iid" else "Non-IID"
        )

        rounds = st.slider(
            "Communication rounds",
            min_value=1,
            max_value=20,
            value=5
        )

    with col2:

        local_epochs = st.slider(
            "Local epochs per round",
            min_value=1,
            max_value=5,
            value=1
        )

        learning_rate = st.select_slider(
            "Learning rate",
            options=[0.001, 0.005, 0.01, 0.02, 0.05],
            value=0.01
        )

    batch_size = st.selectbox(
        "Batch size",
        [32, 64, 128],
        index=0
    )

    st.info(
        "This simulation uses 5 clients. "
        "Each client trains locally before FedAvg aggregation."
    )

    st.divider()

    # -------------------------------------------------
    # RUN EXPERIMENT
    # -------------------------------------------------

    if st.button("Run Federated Experiment", type="primary"):

        try:

            with st.spinner("Loading MNIST dataset..."):
                train_dataset, test_dataset = load_mnist()

            progress_bar = st.progress(0)

            status = st.empty()
            chart_area = st.empty()
            metric_area = st.empty()
            activity_area = st.empty()

            live_history = {
                "Round": [],
                "Training Accuracy": [],
                "Test Accuracy": []
            }

            client_status = {
                i: {
                    "status": "Waiting",
                    "loss": None,
                    "accuracy": None
                }
                for i in range(5)
            }

            # -----------------------------------------
            # PROGRESS CALLBACK
            # -----------------------------------------

            def update_progress(metrics):

                event = metrics["event"]

                # ROUND STARTED
                if event == "round_started":

                    for i in range(5):

                        client_status[i] = {
                            "status": "Waiting",
                            "loss": None,
                            "accuracy": None
                        }

                    status.markdown(
                        f"### Communication Round {metrics['round']}/{rounds}"
                    )

                # CLIENT STARTED
                elif event == "client_started":

                    client_id = metrics["client"]

                    client_status[client_id]["status"] = "Training"

                # CLIENT COMPLETED
                elif event == "client_completed":

                    client_id = metrics["client"]

                    client_status[client_id] = {
                        "status": "Completed",
                        "loss": metrics["loss"],
                        "accuracy": metrics["accuracy"]
                    }

                # ROUND COMPLETED
                elif event == "round_completed":

                    current_round = metrics["round"]

                    progress_bar.progress(
                        current_round / rounds
                    )

                    status.markdown(
                        f"### Communication Round {current_round}/{rounds} completed"
                    )

                    live_history["Round"].append(current_round)

                    live_history["Training Accuracy"].append(
                        metrics["accuracy"]
                    )

                    live_history["Test Accuracy"].append(
                        metrics["test_accuracy"]
                    )

                    chart_area.line_chart(
                        pd.DataFrame(live_history).set_index("Round")
                    )

                    metric_area.markdown(
                        f"""
                        **Global test accuracy:** {metrics['test_accuracy']:.2f}%

                        **Global test loss:** {metrics['test_loss']:.4f}

                        **Global training accuracy:** {metrics['accuracy']:.2f}%
                        """
                    )

                # -------------------------------------
                # CLIENT ACTIVITY DISPLAY
                # -------------------------------------

                
                with activity_area.container():

                    st.markdown("### Client activity")

                    cols = st.columns(5)

                    for i, col in enumerate(cols):

                        client = client_status[i]
                        current_status = client["status"]

                        with col:

                            if current_status == "Completed":
                                st.success(f"Client {i} · Completed")
                                st.metric(
                                    "Local accuracy",
                                    f"{client['accuracy']:.2f}%"
                                )
                                st.caption(f"Loss: {client['loss']:.4f}")

                            elif current_status == "Training":
                                st.warning(f"Client {i} · Training")
                                st.progress(0.5)
                                st.caption("Training local CNN...")

                            else:
                                st.info(f"Client {i} · Waiting")
                                st.caption("Awaiting training")


            # -----------------------------------------
            # START FEDERATED TRAINING
            # -----------------------------------------

            global_model, history = run_federated_training(
                train_dataset,
                test_dataset,
                num_clients=5,
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                partition_type=partition_type,
                progress_callback=update_progress
            )
            st.session_state["latest_history"] = history

            st.success(
                "Federated experiment completed successfully!"
            )

            # Save latest experiment
            st.session_state["latest_history"] = history

            experiment = {
                "run_id": len(st.session_state["experiment_history"]) + 1,

                "distribution": partition_type,
                "rounds": rounds,
                "local_epochs": local_epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,

                "test_accuracy": history["test_accuracy"][-1],
                "test_loss": history["test_loss"][-1],

                "training_accuracy": history["accuracy"][-1],
                "training_loss": history["loss"][-1],

                "history": history.copy()
            }

            st.session_state["experiment_history"].append(experiment)

            st.session_state["latest_config"] = experiment

        except Exception as error:

            st.error(f"Experiment failed: {error}")


# =====================================================
# OVERVIEW
# =====================================================

elif page == "Overview":

    st.markdown(
        '<div class="section-label">PERFORMANCE SNAPSHOT</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    metrics = [
        (c1, "CENTRALIZED ACCURACY", "97.67%", "Complete MNIST dataset"),
        (c2, "FEDERATED IID", "93.58%", "5 clients · 5 rounds"),
        (c3, "FEDERATED NON-IID", "72.11%", "2 classes per client")
    ]

    for col, label, value, caption in metrics:

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-caption">↗ {caption}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.7, 1])

    with left:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        st.subheader("Model performance")

        st.markdown(
            '<p class="muted">Final test accuracy across all three approaches</p>',
            unsafe_allow_html=True
        )

        fig = px.bar(
            results,
            x="Approach",
            y="Test Accuracy",
            color="Approach",
            text="Test Accuracy",
            color_discrete_sequence=[
                "#2DD4BF",
                "#60A5FA",
                "#F59E0B"
            ]
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            marker_line_width=0
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#CBD5E1",
            showlegend=False,
            yaxis=dict(
                range=[0, 110],
                title="Accuracy (%)",
                gridcolor="#293951"
            ),
            xaxis=dict(
                title="",
                showgrid=False
            ),
            margin=dict(
                l=10,
                r=10,
                t=30,
                b=10
            )
        )

        st.plotly_chart(fig, width="stretch")

        st.markdown('</div>', unsafe_allow_html=True)

    with right:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        st.subheader("Experiment setup")

        details = [
            ("Dataset", "MNIST"),
            ("Architecture", "CNN"),
            ("Aggregation", "FedAvg"),
            ("Clients", "5"),
            ("Communication rounds", "5"),
            ("Local epochs", "1"),
            ("Framework", "PyTorch")
        ]

        for key, value in details:

            st.markdown(
                f"""
                <div style="
                    display:flex;
                    justify-content:space-between;
                    padding:10px 0;
                    border-bottom:1px solid #293951;
                ">
                    <span class="muted">{key}</span>
                    <strong style="color:#F8FAFC;font-size:13px;">
                        {value}
                    </strong>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-label">KEY OBSERVATION</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Centralized learning achieved the highest test accuracy. "
        "Federated IID performed relatively close to it, while "
        "Non-IID data distribution presented a greater challenge "
        "for global model performance."
    )

    st.caption(
        "Initial experimental results. Controlled comparisons "
        "with fixed random seeds are still pending."
    )


# =====================================================
# MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.subheader("Learning approach comparison")

    st.dataframe(
        results,
        hide_index=True,
        width="stretch"
    )

    st.bar_chart(
        results.set_index("Approach"),
        y="Test Accuracy"
    )


# =====================================================
# DATA DISTRIBUTION
# =====================================================

elif page == "Data Distribution":

    st.subheader("Client data distribution")

    st.write(
        "Five simulated clients are used. In IID, samples are "
        "randomly distributed. In Non-IID, each client receives "
        "two digit classes."
    )

    for i in range(5):

        st.markdown(f"**Client {i}**")

        st.progress(1.0)

        st.caption(
            f"Non-IID classes: {2*i} and {2*i+1}"
        )


# =====================================================
# TRAINING ANALYSIS
# =====================================================

elif page == "Training Analysis":

    st.subheader("Training performance")

    if st.session_state.get("latest_history") is not None:

        history = st.session_state["latest_history"]

        history_df = pd.DataFrame({
            "Round": history["round"],
            "Training Accuracy": history["accuracy"],
            "Test Accuracy": history["test_accuracy"],
            "Training Loss": history["loss"],
            "Test Loss": history["test_loss"]
        })

        st.line_chart(
            history_df.set_index("Round")[
                ["Training Accuracy", "Test Accuracy"]
            ]
        )

        st.line_chart(
            history_df.set_index("Round")[
                ["Training Loss", "Test Loss"]
            ]
        )

        st.dataframe(
            history_df,
            hide_index=True,
            width="stretch"
        )

    else:

        st.info(
            "Run a federated experiment in the Playground "
            "to view its training history here."
        )




# =====================================================
# EXPERIMENT HISTORY
# =====================================================

elif page == "Experiment History":

    st.subheader("Experiment History")

    experiments = st.session_state["experiment_history"]

    if not experiments:

        st.info(
            "No experiments saved yet. "
            "Run an experiment in the Playground first."
        )

    else:

        st.markdown(
            f"**Total experiments completed: {len(experiments)}**"
        )

        comparison_data = []

        for exp in experiments:

            comparison_data.append({
                "Run": f"Run {exp['run_id']}",
                "Distribution": exp["distribution"].upper(),
                "Rounds": exp["rounds"],
                "Local Epochs": exp["local_epochs"],
                "Learning Rate": exp["learning_rate"],
                "Test Accuracy": exp["test_accuracy"],
                "Test Loss": exp["test_loss"]
            })

        comparison_df = pd.DataFrame(comparison_data)

        st.dataframe(
            comparison_df,
            hide_index=True,
            width="stretch"
        )

        st.divider()

        st.subheader("Test Accuracy Comparison")

        fig = px.bar(
            comparison_df,
            x="Run",
            y="Test Accuracy",
            color="Distribution",
            text="Test Accuracy",
            color_discrete_map={
                "IID": "#2DD4BF",
                "NON_IID": "#F59E0B"
            }
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#CBD5E1",
            yaxis=dict(
                range=[0, 110],
                title="Test Accuracy (%)",
                gridcolor="#293951"
            ),
            xaxis=dict(title=""),
            margin=dict(t=30, b=10)
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        st.subheader("Run Details")

        selected_run = st.selectbox(
            "Select an experiment",
            [f"Run {exp['run_id']}" for exp in experiments]
        )

        selected_id = int(selected_run.split(" ")[1])

        selected = next(
            exp for exp in experiments
            if exp["run_id"] == selected_id
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Test Accuracy",
            f"{selected['test_accuracy']:.2f}%"
        )

        c2.metric(
            "Test Loss",
            f"{selected['test_loss']:.4f}"
        )

        c3.metric(
            "Distribution",
            selected["distribution"].upper()
        )

        st.write("Training configuration:")

        st.json({
            "Rounds": selected["rounds"],
            "Local epochs": selected["local_epochs"],
            "Learning rate": selected["learning_rate"],
            "Batch size": selected["batch_size"]
        })



# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.subheader("About FedLab")

    st.write("""
    FedLab is a Federated Learning simulation using the MNIST
    handwritten digit dataset.

    The project compares centralized training with federated
    training under IID and Non-IID data distributions.

    Five simulated clients locally train CNN models, and their
    model weights are combined using Federated Averaging (FedAvg).

    This is a single-machine simulation of multiple clients,
    not a deployment across separate physical devices.
    """)
