"""Research context and scope for the local Streamlit application."""

import streamlit as st

from src.presentation import show_hero


def show_about() -> None:
    show_hero(
        "About the Project",
        "The AI-Based Phishing Email Detection System explores how evaluation choices affect measured performance.",
        icon="school", context="Critical Thinking research",
    )

    context, experiment = st.columns(2, gap="medium")
    with context, st.container(key="glass-about-context"):
        st.subheader("Research problem")
        st.write("Phishing messages can look like ordinary email. A useful study measures missed phishing and false alarms while accounting for repeated wording and templates.")
        st.subheader("Research question")
        st.write("How do three TF-IDF classifiers compare on English and Spanish email when related messages stay together across training and test folds?")
        st.subheader("Research objectives")
        st.markdown(
            "- Compare accuracy, precision, recall, and F1 on the same folds.\n"
            "- Examine how the grouped evaluation differs from the original Spanish holdout.\n"
            "- Demonstrate how individual classifiers can disagree on the same email."
        )

    with experiment, st.container(key="glass-about-methods"):
        st.subheader("Research methodology")
        st.write(
            "Normalize text, remove exact duplicate records, and group similar messages using overlapping word trigrams. "
            "For English simulations, keep each published template family together. "
            "Fit a fresh TF-IDF vocabulary on each training partition in five stratified, group-aware folds."
        )
        st.subheader("Machine learning algorithms")
        st.markdown(
            "- **Multinomial Naive Bayes** compares class-specific feature weights.\n"
            "- **Logistic Regression** learns a regularized linear decision rule.\n"
            "- **LinearSVC** learns a linear decision boundary based on the separation between classes."
        )
        st.subheader("Technologies used")
        st.write("Python, pandas, NumPy, SciPy, scikit-learn, Joblib, Streamlit, Plotly, Matplotlib, and Seaborn.")

    with st.container(key="glass-about-interpretation"):
        st.subheader("Scientific contributions")
        st.write(
            "The project ties its claims to measured fold predictions, group assignments, model timings, and class counts. "
            "The archived Spanish holdout supports comparison with the grouped evaluation, and the English simulation "
            "shows how models behave when entire templates are held out."
        )
        st.subheader("Limitations and future work")
        st.write(
            "The Spanish corpus represents historical email. The English study uses synthetic examples, and its real-world "
            "accuracy remains unmeasured. Similarity groups can miss paraphrases. A future study should use independently "
            "collected English email and chronological or campaign-level validation. Either prediction can be wrong, "
            "so verify unexpected requests through a trusted channel."
        )


if __name__ == "__main__":
    show_about()
