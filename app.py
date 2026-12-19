import streamlit as st
import os

from career_advisor import load_data, train, plot_recommendation


# Page settings
st.set_page_config(
    page_title="AI Career Advisor",
    page_icon="🎓",
    layout="wide"
)

# Styling
# Professional styling
# Professional styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #071426, #102746);
        color: white;
    }

    h1, h2, h3 {
        color: #ffffff !important;
    }

    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #06b6d4);
        color: white;
        border-radius: 12px;
        border: none;
        font-weight: bold;
        padding: 12px 25px;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.title("🎓 AI Career Advisor")
st.caption("st.markdown("**Developed by:** Pranav (Class 12A2) and Sidharth (Class 12A1)")

st.markdown("""

### Welcome, Future Professional! 👋

Explore career possibilities based on your interests, favourite
subjects and personal skills.

Our AI combines Natural Language Processing and Machine Learning
to recommend career paths that may suit you.
""")

st.divider()


# Load and train the recommendation system
@st.cache_resource
def get_recommender():
    careers, students = load_data()
    recommender = train(careers, students)
    return recommender


with st.spinner("Preparing your AI Career Advisor..."):
    rec = get_recommender()


# Student information
st.subheader("Tell us about yourself")

interests = st.text_area(
    "1. What do you enjoy doing?",
    placeholder="Example: solving puzzles, designing, helping people..."
)

subjects = st.text_input(
    "2. Which school subjects do you like?",
    placeholder="Example: Mathematics, Physics, Computer Science"
)

skills = st.text_input(
    "3. What are you good at?",
    placeholder="Example: coding, communication, creativity..."
)


# Recommendation button
if st.button("🔍 Find My Career", use_container_width=True):

    user_text = ". ".join([interests, subjects, skills])

    if not all([interests.strip(), subjects.strip(), skills.strip()]):
        st.warning("Please answer all three questions.")

    else:
        result = rec.recommend(user_text)

        if result is None:
            st.warning("Please provide a little more detail about yourself.")

        else:
            st.success("Your career analysis is ready!")

            st.subheader("Your Best-Fit Career Area")
            st.header(result["area"])
            st.write(
                f"AI prediction confidence: {result['area_conf']:.1%}"
            )

            st.divider()

            st.subheader("🏆 Your Top 5 Career Matches")

            for number, match in enumerate(result["matches"], 1):

                with st.container(border=True):
                    st.subheader(
                        f"{number}. {match['career']}"
                    )

                    st.write(f"**Match score:** {match['score']:.1%}")
                    st.write(f"**Career area:** {match['area']}")

                    st.write("**Why it matches you:**")
                    st.write(", ".join(match["why"]) if match["why"] else "General profile match")

                    st.write("**What they do:**")
                    st.write(match["description"])

                    st.write("**Study path:**")
                    st.write(match["path"])

                    if match["gaps"]:
                        st.write("**Skills you can develop:**")
                        st.write(", ".join(match["gaps"]))

            # Generate recommendation chart
            os.makedirs("charts", exist_ok=True)

            chart_path = "charts/latest_recommendation.png"

            plot_recommendation(
                rec,
                result,
                chart_path,
                show=False
            )

            st.divider()
            st.subheader("📊 Career Recommendation Analysis")
            st.image(chart_path, use_container_width=True)

st.divider()
st.caption("AI Career Advisor | Educational Project")
