import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="ATS AI Evaluation", page_icon="📊", layout="wide")
st.title("📄 AI-Powered ATS & Algorithmic Fairness Analysis")
st.write("Master's Project — GLiNER extraction, contextual semantic retrieval, and explainable CV-job evaluation.")

def set_navigation(page):
    st.session_state["navigation"] = page


if "navigation" not in st.session_state:
    st.session_state["navigation"] = "Manage Jobs"

st.sidebar.markdown("### Navigation")
for page in ["Manage Jobs", "Evaluate Candidates"]:
    st.sidebar.button(
        page,
        key=f"navigate_{page.lower().replace(' ', '_')}",
        use_container_width=True,
        type="primary" if st.session_state["navigation"] == page else "secondary",
        on_click=set_navigation,
        args=(page,),
    )

menu = st.session_state["navigation"]


def show_evaluation_details(bias_report, weighted_score=None):
    details = (bias_report or {}).get("match_details", {})
    st.markdown("#### 📊 Evaluation overview")
    if weighted_score is not None:
        st.metric("Normalized weighted compatibility", f"{weighted_score:.2f}%")
    results = details.get("match_results", [])
    if results:
        criteria_count = len(results)
        evidence_count = sum(
            1 for item in results
            if item.get("status") in ("Full Match", "Partial Match")
        )
    else:
        criteria_count = details.get("requirements_count", 0)
        evidence_count = details.get("evidence_covered_count", 0)

    cols = st.columns(4)
    cols[0].metric(
        "Evidence coverage",
        f"{evidence_count}/{criteria_count}",
        help="Number of grouped criteria with direct or partial source-grounded evidence. This is not the compatibility score."
    )
    cols[1].metric("Fully matched", details.get("fully_matched", 0))
    cols[2].metric("Partially matched", details.get("partial_matches", 0))
    cols[3].metric("Missing", details.get("missing", 0))

    required_cols = st.columns(2)
    required_cols[0].metric("Required without evidence", details.get("required_without_evidence", 0))
    required_score = details.get("required_only_percent")
    if required_score is None:
        raw_required_score = details.get("required_only_score")
        required_score = (
            round(float(raw_required_score) / 80.0 * 100.0, 2)
            if raw_required_score is not None else None
        )
    required_cols[1].metric(
        "Required-only compatibility",
        f"{required_score:.2f}%" if required_score is not None else "N/A"
    )

    if results:
        st.markdown("#### 🔍 Requirement-by-requirement evidence")
        for index, item in enumerate(results, 1):
            status = item.get("status", "Not assessed")
            icon = "🟢" if status == "Full Match" else "🟡" if status == "Partial Match" else "🔴"
            priority = item.get("priority", "unspecified").replace("_", " ").title()
            with st.expander(f"{icon} {index}. {item.get('requirement', 'Criterion')} — {status} ({priority})"):
                st.write(f"**Category:** {item.get('category', 'Not classified')}")
                st.write(f"**Criterion type:** {item.get('criterion_type', 'Not classified')}")
                st.write(f"**Priority source:** {item.get('priority_source', 'Not stated')}")
                st.write(f"**Weighted points:** {item.get('score', 0)}")
                st.write(f"**Best retrieval similarity:** {item.get('confidence', 0)}%")
                st.write(f"**Evidence assessment:** {item.get('evidence_strength', 'Not available')}")

                source_statements = item.get("source_statements", [])
                if source_statements:
                    st.markdown("**Original job-post statements included in this criterion**")
                    for statement in source_statements:
                        st.write(f"• {statement}")

                components = item.get("component_evidence", [])
                if components:
                    st.markdown("**Component-by-component assessment**")
                    for component in components:
                        component_status = component.get("status", "Missing")
                        component_icon = (
                            "🟢" if component_status == "Full Match"
                            else "🟡" if component_status == "Partial Match"
                            else "🔴"
                        )
                        st.write(
                            f"{component_icon} **{component.get('component', 'Component')}** — "
                            f"{component_status} ({component.get('score', 0)} points)"
                        )
                        if component.get("cv_evidence"):
                            st.caption(component["cv_evidence"])

                excerpt = item.get("cv_evidence", "")
                if excerpt:
                    if item.get("evidence_strength") in (
                        "computed_professional_software_experience_below_minimum",
                        "computed_professional_software_experience_meets_minimum",
                        "no_dated_professional_software_roles_found",
                    ):
                        st.markdown("**Calculated professional experience from CV role dates**")
                    elif item.get("evidence_strength") == "inferred_bachelor_from_completed_relevant_university_study":
                        st.markdown("**Inferred bachelor-level qualification from programme and completed dates**")
                    elif item.get("evidence_strength") == "contextual_transferable_evidence":
                        st.markdown("**Transferable CV context (not direct proof of the exact task)**")
                    elif item.get("evidence_strength") == "component_coverage_partial":
                        st.markdown("**Supporting excerpts by requirement component**")
                    else:
                        st.markdown("**Supporting CV excerpt**")
                    st.info(excerpt)
                else:
                    closest = item.get("closest_evidence", {})
                    if closest.get("text"):
                        st.markdown("**Closest retrieved passage (not accepted as evidence)**")
                        st.info(
                            f"{closest.get('text', '')}\n\n"
                            f"Passage type: {closest.get('evidence_type', 'context')} | "
                            f"Retrieval similarity: {round(closest.get('similarity', 0) * 100, 1)}%"
                        )
                    else:
                        st.warning("No substantive CV passage was available for comparison.")
                st.caption(item.get("evidence_note", ""))

                alternatives = item.get("alternative_evidence", [])
                if alternatives:
                    st.markdown("**Alternative retrieved excerpts**")
                    for alternative in alternatives:
                        st.write(
                            f"• {alternative.get('text', '')} — "
                            f"similarity {alternative.get('similarity', 0)}"
                        )

    requirements = details.get("requirements", [])
    if requirements:
        with st.expander("📌 Grouped job criteria and original statements"):
            display_requirements = []
            for item in requirements:
                row = dict(item)
                row["entities"] = ", ".join(
                    entity.get("text", "") for entity in item.get("entities", [])
                )
                row["source_statements"] = " | ".join(item.get("source_statements", []))
                row.pop("source_details", None)
                display_requirements.append(row)
            st.dataframe(pd.DataFrame(display_requirements), use_container_width=True, hide_index=True)

    excluded = details.get("excluded_job_information", [])
    if excluded:
        with st.expander("🚫 Excluded job-post information (not scored)"):
            st.caption(
                "Each entry is excluded for the reason shown. These may be section headings, general role summaries, "
                "posting context, or employer-provided benefits and compensation rather than independently assessable criteria."
            )
            st.dataframe(pd.DataFrame(excluded), use_container_width=True, hide_index=True)

    cv_evidence = details.get("cv_evidence", [])
    if cv_evidence:
        with st.expander("📄 Extracted CV evidence and context"):
            st.dataframe(
                pd.DataFrame([{
                    "CV excerpt": item.get("text", ""),
                    "Evidence type": item.get("evidence_type", "context"),
                    "GLiNER entities": ", ".join(
                        entity.get("text", "") for entity in item.get("entities", [])
                    )
                } for item in cv_evidence]),
                use_container_width=True,
                hide_index=True,
            )



if menu == "Manage Jobs":
    st.header("📌 Add New Job Post")
    with st.form("job_form"):
        title = st.text_input("Job Title")
        description = st.text_area("Job Description (responsibilities and requirements)", height=220)
        submitted = st.form_submit_button("Create Job")
        if submitted:
            if title and description:
                try:
                    response = requests.post(
                        f"{API_URL}/jobs/",
                        json={"title": title, "description": description},
                        timeout=30
                    )
                    if response.status_code == 200:
                        st.success("Job created successfully!")
                    else:
                        st.error(f"Could not create job: {response.text}")
                except requests.RequestException as exc:
                    st.error(f"API connection error: {exc}")
            else:
                st.warning("All fields are required.")

    st.subheader("📋 Active Jobs")
    try:
        response = requests.get(f"{API_URL}/jobs/", timeout=15)
        if response.status_code == 200 and response.json():
            for job in response.json():
                job_id_to_delete = job["id"]
                with st.expander(f"🔹 {job['title']} (ID: {job_id_to_delete})"):
                    st.write(job["description"])
                    pending_job = st.session_state.get("confirm_delete_job_id")
                    if pending_job == job_id_to_delete:
                        st.warning(
                            "This permanently deletes the job and its evaluations. "
                            "Candidate profiles and uploaded CV files will be kept."
                        )
                        confirm_col, cancel_col = st.columns(2)
                        if confirm_col.button(
                            "Confirm delete job",
                            key=f"confirm_delete_job_{job_id_to_delete}",
                            type="primary",
                        ):
                            try:
                                delete_response = requests.delete(
                                    f"{API_URL}/jobs/{job_id_to_delete}/", timeout=30
                                )
                                if delete_response.status_code == 200:
                                    st.session_state.pop("confirm_delete_job_id", None)
                                    st.success("Job deleted successfully.")
                                    st.rerun()
                                else:
                                    st.error(f"Could not delete job: {delete_response.text}")
                            except requests.RequestException as exc:
                                st.error(f"API connection error: {exc}")
                        if cancel_col.button(
                            "Cancel",
                            key=f"cancel_delete_job_{job_id_to_delete}",
                        ):
                            st.session_state.pop("confirm_delete_job_id", None)
                            st.rerun()
                    elif st.button(
                        "🗑️ Delete job",
                        key=f"delete_job_{job_id_to_delete}",
                    ):
                        st.session_state["confirm_delete_job_id"] = job_id_to_delete
                        st.rerun()
        elif response.status_code == 200:
            st.info("No jobs have been created yet.")
    except requests.RequestException as exc:
        st.error(f"API connection error: {exc}")

elif menu == "Evaluate Candidates":
    st.header("📂 Candidate CV Compatibility")
    try:
        response = requests.get(f"{API_URL}/jobs/", timeout=15)
        response.raise_for_status()
        available_jobs = response.json()
    except requests.RequestException as exc:
        st.error(f"Could not load jobs: {exc}")
        available_jobs = []

    if available_jobs:
        jobs = {f"{job['title']} (ID: {job['id']})": job["id"] for job in available_jobs}
        selected_job = st.selectbox("Select Target Job", list(jobs.keys()))
        job_id = jobs[selected_job]

        st.divider()
        uploaded_file = st.file_uploader("Upload CV (.pdf)", type=["pdf"])
        if uploaded_file and st.button("Process & Evaluate CV"):
            with st.spinner("Extracting job criteria and CV context, then retrieving evidence..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                try:
                    result = requests.post(
                        f"{API_URL}/jobs/{job_id}/upload-cv/",
                        files=files,
                        timeout=900
                    )
                    if result.status_code == 200:
                        data = result.json()
                        st.success(
                            f"Processed: {data['full_name']} | Weighted compatibility: {data['match_score']}%"
                        )
                        summary = data.get("evaluation_summary", {})
                        st.metric(
                            "Normalized weighted compatibility",
                            f"{data.get('match_score', 0):.2f}%"
                        )
                        evidence_count = summary.get("evidence_covered_count", 0)
                        criteria_count = summary.get("requirements_count", 0)
                        cols = st.columns(4)
                        cols[0].metric("Evidence coverage", f"{evidence_count}/{criteria_count}")
                        cols[1].metric("Fully matched", summary.get("fully_matched", 0))
                        cols[2].metric("Partially matched", summary.get("partial_matches", 0))
                        cols[3].metric("Missing", summary.get("missing", 0))
                        required_cols = st.columns(2)
                        required_cols[0].metric(
                            "Required without evidence",
                            summary.get("required_without_evidence", 0)
                        )
                        required_score = summary.get("required_only_percent")
                        required_cols[1].metric(
                            "Required-only compatibility",
                            f"{required_score:.2f}%" if required_score is not None else "N/A"
                        )
                    else:
                        st.error(f"Evaluation failed: {result.text}")
                except requests.RequestException as exc:
                    st.error(f"API request failed: {exc}")

        st.divider()
        st.subheader("🏆 Live Leaderboard & Explainable Evidence")
        try:
            leaderboard_response = requests.get(
                f"{API_URL}/jobs/{job_id}/leaderboard/", timeout=30
            )
            leaderboard_response.raise_for_status()
            leaderboard = leaderboard_response.json()
            if leaderboard:
                for index, candidate in enumerate(leaderboard, 1):
                    score = candidate.get("match_score", 0)
                    color = "🟢" if score >= 75 else "🟡" if score >= 50 else "🔴"
                    with st.expander(
                        f"#{index} — {candidate.get('full_name', 'Unknown')} {color} ({score:.2f}%)"
                    ):
                        st.caption(f"Last evaluated: {candidate.get('submitted_at', 'Unknown')}")
                        st.write(f"**Contact:** {candidate.get('email', 'Unspecified')} | {candidate.get('phone', 'Unspecified')}")
                        show_evaluation_details(
                            candidate.get("bias_report", {}),
                            candidate.get("match_score"),
                        )

                        candidate_id = candidate.get("candidate_id")
                        pending_candidate = st.session_state.get("confirm_delete_candidate_id")
                        if pending_candidate == candidate_id:
                            st.warning(
                                "This permanently deletes the candidate profile, uploaded CV, "
                                "and all evaluations for this candidate across every job."
                            )
                            confirm_col, cancel_col = st.columns(2)
                            if confirm_col.button(
                                "Confirm delete candidate",
                                key=f"confirm_delete_candidate_{candidate_id}",
                                type="primary",
                            ):
                                try:
                                    delete_response = requests.delete(
                                        f"{API_URL}/candidates/{candidate_id}/", timeout=30
                                    )
                                    if delete_response.status_code == 200:
                                        st.session_state.pop("confirm_delete_candidate_id", None)
                                        st.success("Candidate and associated evaluations deleted.")
                                        st.rerun()
                                    else:
                                        st.error(
                                            f"Could not delete candidate: {delete_response.text}"
                                        )
                                except requests.RequestException as exc:
                                    st.error(f"API connection error: {exc}")
                            if cancel_col.button(
                                "Cancel",
                                key=f"cancel_delete_candidate_{candidate_id}",
                            ):
                                st.session_state.pop("confirm_delete_candidate_id", None)
                                st.rerun()
                        elif st.button(
                            "🗑️ Delete candidate",
                            key=f"delete_candidate_{candidate_id}",
                        ):
                            st.session_state["confirm_delete_candidate_id"] = candidate_id
                            st.rerun()
            else:
                st.info("No candidates have been evaluated for this job yet.")
        except requests.RequestException as exc:
            st.error(f"Could not load the leaderboard: {exc}")
    else:
        st.info("Create a job first in the Manage Jobs section.")
