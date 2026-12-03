from pathlib import Path
import streamlit as st
import pickle
import pandas as pd
import requests
import random
import altair as alt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Configuration
st.set_page_config(
    page_title="CineMatch | AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Data
@st.cache_resource
def load_data():
    app_dir = Path(__file__).resolve().parent
    model_dir = app_dir / "model"
    movies_path = model_dir / "movies.pkl"
    if not movies_path.is_file():
        movies_path = app_dir / "movies.pkl"

    if not movies_path.is_file():
        raise FileNotFoundError(
            f"Movie data was not found at {model_dir / 'movies.pkl'} or "
            f"{app_dir / 'movies.pkl'}."
        )

    with movies_path.open("rb") as movies_file:
        movies = pickle.load(movies_file)

    similarity_paths = (model_dir / "similarity.pkl", app_dir / "similarity.pkl")
    similarity_path = next((path for path in similarity_paths if path.is_file()), None)
    if similarity_path is not None:
        with similarity_path.open("rb") as similarity_file:
            similarity = pickle.load(similarity_file)
    else:
        if "tags" not in movies.columns:
            raise ValueError(
                "The movie data has no 'tags' column to rebuild the similarity matrix."
            )
        with st.spinner("Building the movie similarity matrix for first launch..."):
            vectors = CountVectorizer(
                max_features=5000, stop_words="english"
            ).fit_transform(movies["tags"].fillna("").astype(str))
            similarity = cosine_similarity(vectors)

    expected_shape = (len(movies), len(movies))
    if similarity.shape != expected_shape:
        raise ValueError(
            f"The similarity matrix has shape {similarity.shape}; "
            f"expected {expected_shape} for the movie data."
        )
    return movies, similarity


try:
    movies, similarity = load_data()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Could not load the movie recommendation data: {error}")
    st.stop()
movie_titles = list(movies['title'].values)
default_movie = "Avatar" if "Avatar" in movie_titles else movie_titles[0]


# Fetch Movie Details & Poster with Caching
@st.cache_data(show_spinner=False)
def get_movie_details(title, movie_id=None):
    # Try fetching details and high-res poster from OMDb API
    try:
        url = "https://www.omdbapi.com/"
        response = requests.get(url, params={"t": title, "apikey": "trilogy"}, timeout=4)
        data = response.json()
        if data.get("Response") == "True":
            poster = data.get("Poster")
            if not poster or poster == "N/A":
                poster = "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?w=500&auto=format&fit=crop&q=60"
            return {
                "title": data.get("Title", title),
                "year": data.get("Year", "N/A"),
                "genre": data.get("Genre", "Film"),
                "rating": data.get("imdbRating", "N/A"),
                "plot": data.get("Plot", "No plot overview available."),
                "director": data.get("Director", "N/A"),
                "actors": data.get("Actors", "N/A"),
                "poster": poster
            }
    except Exception:
        pass

    # Fallback to TMDB API if available
    if movie_id:
        try:
            url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=8265ac1679637bc7ff91008432f55e37&language=en-US"
            data = requests.get(url, timeout=2).json()
            poster_path = data.get("poster_path")
            if poster_path:
                return {
                    "title": data.get("title", title),
                    "year": str(data.get("release_date", ""))[:4] or "N/A",
                    "genre": ", ".join([g["name"] for g in data.get("genres", [])]) or "Film",
                    "rating": str(round(data.get("vote_average", 0), 1)) or "N/A",
                    "plot": data.get("overview", "No plot overview available."),
                    "director": "N/A",
                    "actors": "N/A",
                    "poster": "https://image.tmdb.org/t/p/w500/" + poster_path
                }
        except Exception:
            pass

    # Fallback placeholder if no API returns data
    return {
        "title": title,
        "year": "N/A",
        "genre": "Film",
        "rating": "N/A",
        "plot": "Explore recommendations below based on content and keyword similarities.",
        "director": "N/A",
        "actors": "N/A",
        "poster": "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?w=500&auto=format&fit=crop&q=60"
    }


# Recommendation Engine
def recommend(movie, top_n=5):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:top_n + 1]

    recommendations = []
    for i in movies_list:
        idx = i[0]
        score = i[1]
        m_id = movies.iloc[idx]['movie_id']
        m_title = movies.iloc[idx]['title']
        details = get_movie_details(m_title, m_id)
        details['similarity_score'] = score
        details['match_percent'] = round(score * 100, 1)
        recommendations.append(details)

    return recommendations


def rating_value(item):
    try:
        return float(item["rating"])
    except (TypeError, ValueError):
        return 0.0


def explore_recommendation(movie):
    st.session_state.current_movie = movie
    st.session_state.movie_picker = movie
    st.session_state.cached_recommendations = None
    st.session_state.last_recommended_for = None
    st.session_state.last_recommended_count = None
    st.session_state.auto_recommend = True


# Session State Management
st.session_state.setdefault("current_movie", default_movie)
st.session_state.setdefault("movie_picker", st.session_state.current_movie)
st.session_state.setdefault("last_recommended_for", None)
st.session_state.setdefault("last_recommended_count", None)
st.session_state.setdefault("cached_recommendations", None)
st.session_state.setdefault("auto_recommend", False)


# Sidebar Controls
with st.sidebar:
    st.badge("CINEMATCH", icon=":material/local_movies:", color="orange")
    st.caption("YOUR PERSONAL MOVIE GUIDE")

    with st.container(border=True):
        st.markdown("#### Your preferences")
        top_n = st.slider("Recommendations", min_value=4, max_value=10, value=5, step=1)
        if st.button(
            "Surprise me",
            width="stretch",
            type="primary",
            icon=":material/shuffle:",
        ):
            st.session_state.current_movie = random.choice(movie_titles)
            st.session_state.movie_picker = st.session_state.current_movie
            st.session_state.cached_recommendations = None
            st.session_state.last_recommended_for = None
            st.session_state.last_recommended_count = None
            st.rerun()

    with st.container(border=True):
        st.markdown("#### The collection")
        c1, c2 = st.columns(2)
        c1.metric("Movies", f"{len(movies):,}")
        c2.metric("Features", "5,000")
        st.caption("Matches use story, genres, cast, and crew.")

    st.link_button(
        "View project on GitHub",
        "https://github.com/Aniketsingh-45/movie_recommanding_system",
        width="stretch",
        icon=":material/code:",
    )


# Hero Section
with st.container(border=True):
    st.badge("THE CINEMATCH EDITION", icon=":material/local_movies:", color="orange")
    st.title("A better kind of movie night.")
    st.write(
        "Tell us what you love. We'll find the stories, worlds, and filmmakers "
        "you might want to spend an evening with."
    )

st.markdown("#### Start with a favorite")
quick_picks = ["The Dark Knight", "Inception", "Interstellar", "The Avengers"]
with st.container(horizontal=True):
    for quick_pick in quick_picks:
        if quick_pick in movie_titles and st.button(
            quick_pick, key=f"quick_pick_{quick_pick}", type="tertiary"
        ):
            st.session_state.current_movie = quick_pick
            st.session_state.movie_picker = quick_pick
            st.session_state.cached_recommendations = None
            st.session_state.last_recommended_for = None
            st.session_state.last_recommended_count = None
            st.rerun()

# Main Search & Interactive Selector
col_search, col_btn = st.columns([4, 1], gap="medium")

with col_search:
    selected_movie = st.selectbox(
        "Search or pick a movie:",
        options=movie_titles,
        key="movie_picker",
        help="Type to search among 4,800+ movies"
    )
    if selected_movie != st.session_state.current_movie:
        st.session_state.current_movie = selected_movie
        st.session_state.cached_recommendations = None
        st.session_state.last_recommended_for = None
        st.session_state.last_recommended_count = None

with col_btn:
    st.write("")
    st.write("")
    recommend_clicked = st.button(
        "Find my next movie", type="primary", width="stretch",
        icon=":material/arrow_forward:"
    )


# Interactive Spotlight Card for Selected Movie
selected_details = get_movie_details(st.session_state.current_movie)

with st.container(border=True):
    st.markdown("#### Your starting point")
    spot_col1, spot_col2 = st.columns([1, 4], gap="large")
    with spot_col1:
        with st.container(horizontal_alignment="center"):
            st.image(selected_details["poster"], width=180)
    with spot_col2:
        st.subheader(selected_details["title"])
        with st.container(horizontal=True):
            st.badge(f"⭐ {selected_details['rating']} / 10", color="orange")
            st.badge(f"📅 {selected_details['year']}", color="gray")
            st.badge(f"🏷️ {selected_details['genre']}", color="violet")
        st.markdown(f"**Director:** {selected_details['director']} | **Cast:** {selected_details['actors']}")
        st.write(selected_details['plot'])

# Perform Recommendation on Click or Load from Cache
should_recommend = recommend_clicked or st.session_state.auto_recommend or (
    st.session_state.cached_recommendations is not None
    and (
        st.session_state.last_recommended_for != st.session_state.current_movie
        or st.session_state.last_recommended_count != top_n
    )
)

if should_recommend or (
    st.session_state.cached_recommendations is not None
    and st.session_state.last_recommended_for == st.session_state.current_movie
    and st.session_state.last_recommended_count == top_n
):
    if should_recommend:
        with st.spinner("Analyzing similarity vectors and gathering posters..."):
            recommendations = recommend(st.session_state.current_movie, top_n=top_n)
            st.session_state.cached_recommendations = recommendations
            st.session_state.last_recommended_for = st.session_state.current_movie
            st.session_state.last_recommended_count = top_n
            st.session_state.auto_recommend = False
    else:
        recommendations = st.session_state.cached_recommendations

    sort_order = st.segmented_control(
        "Sort recommendations",
        options=["Best match", "Top rated"],
        default="Best match",
        key="recommendation_sort",
    )
    if sort_order == "Top rated":
        recommendations = sorted(
            recommendations,
            key=lambda item: (rating_value(item), item["match_percent"]),
            reverse=True,
        )

    # Navigation Tabs
    tab_rec, tab_analytics, tab_engine = st.tabs([
        "Recommended movies",
        "Match insights",
        "How it works"
    ])

    # Tab 1: Visual Recommendations Grid
    with tab_rec:
        st.markdown(f"### Similar to *{st.session_state.current_movie}*")
        
        # Use compact four-card rows to keep movie details readable.
        cols_per_row = 4
        for row_start in range(0, len(recommendations), cols_per_row):
            batch = recommendations[row_start:row_start + cols_per_row]
            cols = st.columns(len(batch), gap="medium")
            for item_index, (col, item) in enumerate(zip(cols, batch), start=row_start):
                with col:
                    with st.container(border=True):
                        with st.container(horizontal_alignment="center"):
                            st.image(item["poster"], width=180)
                        st.markdown(f"**{item['title']}**")
                        with st.container(horizontal=True):
                            st.badge(f"⭐ {item['rating']}", color="orange")
                            st.badge(f"{item['match_percent']}% match", color="green")
                        with st.expander("Synopsis"):
                            st.markdown(f"**Genre:** {item['genre']}")
                            st.markdown(f"**Director:** {item['director']}")
                            st.caption(item['plot'])
                        st.button(
                            "Explore this movie",
                            key=f"explore_{item_index}",
                            width="stretch",
                            icon=":material/arrow_forward:",
                            on_click=explore_recommendation,
                            args=(item["title"],),
                        )

    # Tab 2: Similarity Analytics
    with tab_analytics:
        st.markdown("### Match comparison")
        st.caption(f"Cosine similarity scores measured against **{st.session_state.current_movie}**")

        chart_df = pd.DataFrame({
            "Movie": [m["title"] for m in recommendations],
            "Match Percentage (%)": [m["match_percent"] for m in recommendations],
            "IMDb Rating": [rating_value(m) for m in recommendations]
        })

        chart = alt.Chart(chart_df).mark_bar(
            cornerRadiusTopRight=8,
            cornerRadiusBottomRight=8,
            height=28
        ).encode(
            x=alt.X("Match Percentage (%):Q", title="Cosine Similarity Score (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Movie:N", sort="-x", title=""),
            color=alt.Color("Match Percentage (%):Q", scale=alt.Scale(scheme="plasma"), legend=None),
            tooltip=["Movie", "Match Percentage (%)", "IMDb Rating"]
        ).properties(height=350)

        st.altair_chart(chart, width="stretch")

        m_col1, m_col2, m_col3 = st.columns(3)
        top_match = max(recommendations, key=lambda item: item["match_percent"])
        avg_match = round(sum([m["match_percent"] for m in recommendations]) / len(recommendations), 1)
        m_col1.metric("Highest Similarity Match", f"{top_match['title']}", f"{top_match['match_percent']}%")
        m_col2.metric("Average Recommendation Match", f"{avg_match}%")
        m_col3.metric("Total Recommendations", f"{len(recommendations)}")

    # Tab 3: Engine Deep Dive
    with tab_engine:
        st.markdown("### How content-based filtering works")
        st.markdown("""
        This recommendation engine computes similarities using **natural language processing (NLP)** and **vector space modeling**:
        
        1. **Feature Extraction**:
           - Merged metadata fields: `overview`, `genres`, `keywords`, top 3 `cast` members, and the `director`.
           - Entities with multiple words (e.g. *James Cameron* $\\rightarrow$ *jamescameron*) were joined to avoid false overlap with other entities sharing common names.
        
        2. **Text Normalization & Stemming**:
           - Applied **PorterStemmer** from NLTK to reduce words to their root forms (e.g. *activities*, *activity* $\\rightarrow$ *activ*).
        
        3. **Vectorization**:
           - Extracted the **5,000 most frequent words** using Scikit-Learn's `CountVectorizer(stop_words='english')`.
           - Formed a $4,806 \\times 5,000$ sparse feature matrix.
        
        4. **Cosine Similarity Metric**:
           - Computed angular distance between movie vectors:
        """)
        st.latex(r"\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}")
        st.info("The closer the cosine value is to 1, the more similar the themes, crew, and narrative tags between the movies.")

else:
    st.info(
        "Choose a movie and select **Find my next movie** to get a hand-picked list.",
        icon=":material/lightbulb:",
    )