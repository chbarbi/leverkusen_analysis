"""
Bayer Leverkusen 2023-24 Bundesliga Pass Networks
==================================================
Interactive script: enter an opponent's name and get side-by-side
pass network maps for Bayer Leverkusen and that opponent, styled in
each club's official Bundesliga colours.

Usage
-----
    python leverkusen_pass_networks.py

Dependencies
------------
    pip install mplsoccer statsbombpy pandas numpy matplotlib
"""

import difflib

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
# from matplotlib import font_manager
from mplsoccer import Sbopen, VerticalPitch

# ──────────────────────────────────────────────────────────────────────────────
# 1.  CLUB COLOUR PALETTE
#     primary  → marker fill & line colour
#     secondary → marker edge colour & annotation text colour
# ──────────────────────────────────────────────────────────────────────────────
TEAM_COLORS = {
    "Bayer Leverkusen":          {"primary": "#E32221", "secondary": "#F3E500"},
    "Bayern Munich":             {"primary": "#DC052D", "secondary": "#FFFFFF"},
    "Borussia Dortmund":         {"primary": "#FDE100", "secondary": "#1A1A1A"},
    "RB Leipzig":                {"primary": "#CC0000", "secondary": "#003B79"},
    "VfB Stuttgart":             {"primary": "#E32219", "secondary": "#FFFFFF"},
    "Borussia Mönchengladbach":  {"primary": "#1A1A1A", "secondary": "#FFFFFF"},
    "Freiburg":                  {"primary": "#E32219", "secondary": "#1A1A1A"},
    "Eintracht Frankfurt":       {"primary": "#E1000F", "secondary": "#1A1A1A"},
    "Hoffenheim":                {"primary": "#1763A5", "secondary": "#FFFFFF"},
    "FC Köln":                   {"primary": "#E32219", "secondary": "#FFFFFF"},
    "Augsburg":                  {"primary": "#BA3733", "secondary": "#3A7A3A"},
    "FSV Mainz 05":              {"primary": "#FD1220", "secondary": "#FFFFFF"},
    "Werder Bremen":             {"primary": "#1D7C3A", "secondary": "#FFFFFF"},
    "Bochum":                    {"primary": "#1050A0", "secondary": "#FFFFFF"},
    "Wolfsburg":                 {"primary": "#65B32E", "secondary": "#FFFFFF"},
    "Union Berlin":              {"primary": "#D4011D", "secondary": "#F9E500"},
    "Darmstadt 98":              {"primary": "#003DA5", "secondary": "#FFFFFF"},
    "FC Heidenheim":             {"primary": "#E2001A", "secondary": "#003B79"},
}

# Canonical names as stored in StatsBomb data
# (StatsBomb uses these exact strings)
STATSBOMB_NAMES = {
    "bayer leverkusen":          "Bayer Leverkusen",
    "bayern munich":             "Bayern Munich",
    "borussia dortmund":         "Borussia Dortmund",
    "rb leipzig":                "RB Leipzig",
    "stuttgart":                 "VfB Stuttgart",
    "vfb stuttgart":             "VfB Stuttgart",
    "borussia mönchengladbach":  "Borussia Mönchengladbach",
    "borussia monchengladbach":  "Borussia Mönchengladbach",
    "sc freiburg":               "Freiburg",
    "freiburg":                  "Freiburg",
    "eintracht frankfurt":       "Eintracht Frankfurt",
    "frankfurt":                 "Eintracht Frankfurt",
    "tsg hoffenheim":            "Hoffenheim",
    "hoffenheim":                "Hoffenheim",
    "1. fc köln":                "FC Köln",
    "1. fc koln":                "FC Köln",
    "cologne":                   "FC Köln",
    "koln":                      "FC Köln",
    "fc augsburg":               "Augsburg",
    "augsburg":                  "Augsburg",
    "1. fsv mainz 05":           "FSV Mainz 05",
    "mainz":                     "FSV Mainz 05",
    "mainz 05":                  "FSV Mainz 05",
    "sv werder bremen":          "Werder Bremen",
    "werder bremen":             "Werder Bremen",
    "bremen":                    "Werder Bremen",
    "vfl bochum":                "Bochum",
    "bochum":                    "Bochum",
    "vfl wolfsburg":             "Wolfsburg",
    "wolfsburg":                 "Wolfsburg",
    "1. fc union berlin":        "Union Berlin",
    "union berlin":              "Union Berlin",
    "sv darmstadt 98":           "Darmstadt 98",
    "darmstadt":                 "Darmstadt 98",
    "darmstadt 98":              "Darmstadt 98",
    "1. fc heidenheim":          "FC Heidenheim",
    "heidenheim":                "FC Heidenheim",
}

# All valid opponent names (Bundesliga 2023-24 minus Leverkusen)
VALID_OPPONENTS = [v for v in TEAM_COLORS if v != "Bayer Leverkusen"]

LEVERKUSEN = "Bayer Leverkusen"

# ──────────────────────────────────────────────────────────────────────────────
# 2.  HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────

def resolve_opponent_name(user_input: str) -> str | None:
    """
    Convert free-text user input to a canonical StatsBomb team name.
    Returns None if the input cannot be matched confidently.
    """
    normalised = user_input.strip().lower()

    # Direct lookup
    if normalised in STATSBOMB_NAMES:
        return STATSBOMB_NAMES[normalised]

    # Fuzzy match against all alias keys
    all_keys = list(STATSBOMB_NAMES.keys())
    close = difflib.get_close_matches(normalised, all_keys, n=1, cutoff=0.6)
    if close:
        return STATSBOMB_NAMES[close[0]]

    return None


def get_season_matches(parser: Sbopen) -> pd.DataFrame:
    """Fetch the Leverkusen 2023-24 Bundesliga match list from StatsBomb."""
    # competition_id=9 is Bundesliga; season_id=281 is 2023/24
    matches = parser.match(competition_id=9, season_id=281)
    mask = (matches["home_team_name"] == LEVERKUSEN) | \
           (matches["away_team_name"] == LEVERKUSEN)
    return matches[mask].reset_index(drop=True)


def find_match(matches: pd.DataFrame, opponent: str) -> pd.DataFrame:
    """
    Return rows from matches for Leverkusen vs opponent.
    There may be 2 (home + away). Returns empty DataFrame if not found.
    """
    mask = (matches["home_team_name"] == opponent) | \
           (matches["away_team_name"] == opponent)
    return matches[mask].reset_index(drop=True)


def build_pass_df(
    event: pd.DataFrame,
    lineup: pd.DataFrame,
    team_name: str,
    sub_index: int,
) -> pd.DataFrame:
    """
    Filter completed, non-throw-in passes for team_name up to the first
    substitution, then attach player nicknames.
    """
    mask = (
        (event["type_name"] == "Pass") &
        (event["team_name"] == team_name) &
        (event["index"] < sub_index) &
        (event["outcome_name"].isnull()) &
        (event["sub_type_name"] != "Throw-in")
    )
    df = event.loc[mask].copy()

    # Cast IDs before merging
    df["player_id"] = df["player_id"].astype("int64")
    df["pass_recipient_id"] = df["pass_recipient_id"].astype("int64")
    lu = lineup[["player_id", "player_nickname"]].copy()
    lu["player_id"] = lu["player_id"].astype("int64")

    # Merge passer name
    df = df.merge(lu, on="player_id", how="left", suffixes=("", "_right"))
    # Merge receiver name
    df = df.merge(
        lu,
        left_on="pass_recipient_id",
        right_on="player_id",
        how="left",
        suffixes=("", "_receiver"),
    )
    df.rename(
        columns={
            "player_nickname": "passer_name",
            "player_nickname_receiver": "receiver_name",
        },
        inplace=True,
    )

    # Use last name only (falls back gracefully to full name if single token)
    for col in ("passer_name", "receiver_name"):
        df[col] = df[col].apply(lambda x: str(x).split()[-1])

    return df


def build_scatter(df_pass: pd.DataFrame) -> pd.DataFrame:
    """Compute average position and pass count for each player."""
    rows = []
    for name in df_pass["passer_name"].unique():
        passx = df_pass.loc[df_pass["passer_name"] == name, "x"].to_numpy()
        recx  = df_pass.loc[df_pass["receiver_name"] == name, "end_x"].to_numpy()
        passy = df_pass.loc[df_pass["passer_name"] == name, "y"].to_numpy()
        recy  = df_pass.loc[df_pass["receiver_name"] == name, "end_y"].to_numpy()
        n_passes = df_pass.loc[df_pass["passer_name"] == name].shape[0]
        rows.append({
            "passer_name": name,
            "x": np.mean(np.concatenate([passx, recx])),
            "y": np.mean(np.concatenate([passy, recy])),
            "no": n_passes,
        })
    scatter = pd.DataFrame(rows)
    scatter["marker_size"] = scatter["no"] / scatter["no"].max() * 1800
    return scatter


def build_lines(df_pass: pd.DataFrame) -> pd.DataFrame:
    """Count passes between every player pair."""
    df_pass = df_pass.copy()
    df_pass["pair_key"] = df_pass.apply(
        lambda r: "_".join(sorted([r["passer_name"], r["receiver_name"]])),
        axis=1,
    )
    lines = (
        df_pass.groupby("pair_key")["x"]
        .count()
        .reset_index()
        .rename(columns={"x": "pass_count"})
    )
    return lines


def draw_network(
    ax,
    pitch: VerticalPitch,
    scatter: pd.DataFrame,
    lines: pd.DataFrame,
    team_name: str,
) -> None:
    """
    Draw one pass network on ax using the club's official colours.
    """
    colors = TEAM_COLORS.get(team_name, {"primary": "#CCCCCC", "secondary": "#FFFFFF"})
    primary   = colors["primary"]
    secondary = colors["secondary"]

    # ── Connection lines ──────────────────────────────────────────────────────
    for _, row in lines.iterrows():
        p1, p2 = row["pair_key"].split("_", 1)
        # Both players must appear in scatter
        if p1 not in scatter["passer_name"].values or \
           p2 not in scatter["passer_name"].values:
            continue
        x1 = scatter.loc[scatter["passer_name"] == p1, "x"].iloc[0]
        y1 = scatter.loc[scatter["passer_name"] == p1, "y"].iloc[0]
        x2 = scatter.loc[scatter["passer_name"] == p2, "x"].iloc[0]
        y2 = scatter.loc[scatter["passer_name"] == p2, "y"].iloc[0]
        lw = row["pass_count"] / lines["pass_count"].max() * 10
        pitch.lines(
            x1, y1, x2, y2,
            lw=lw,
            color=primary,
            alpha=0.65,
            zorder=2,
            ax=ax,
        )

    # ── Player markers ────────────────────────────────────────────────────────
    pitch.scatter(
        scatter["x"],
        scatter["y"],
        s=scatter["marker_size"],
        color=primary,
        edgecolors=secondary,
        linewidth=2,
        alpha=1,
        zorder=3,
        ax=ax,
    )

    # ── Player labels ─────────────────────────────────────────────────────────
    for _, row in scatter.iterrows():
        pitch.annotate(
            row["passer_name"],
            xy=(row["x"], row["y"]),
            color="white",
            va="center",
            ha="center",
            fontsize=7,
            fontweight="bold",
            zorder=4,
            ax=ax,
            path_effects=[
                pe.withStroke(linewidth=2.5, foreground="#1A1A2E"),
            ],
        )


# ──────────────────────────────────────────────────────────────────────────────
# 3.  MAIN PLOTTING FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def plot_match_networks(match_row: pd.Series) -> None:
    """
    Given a single match row from the StatsBomb matches DataFrame,
    fetch event data and render side-by-side pass networks.
    """
    parser   = Sbopen()
    match_id = int(match_row["match_id"])

    home_team = match_row["home_team_name"]
    away_team = match_row["away_team_name"]

    # Identify which team is Leverkusen and which is the opponent
    if home_team == LEVERKUSEN:
        team1, team2 = LEVERKUSEN, away_team
    else:
        team1, team2 = LEVERKUSEN, home_team

    score_home = int(match_row["home_score"])
    score_away = int(match_row["away_score"])
    match_date = str(match_row["match_date"])[:10]

    print(f"\nLoading event data for match {match_id} …")
    lineup = parser.lineup(match_id)
    lineup = lineup.sort_values("jersey_number")[
        ["player_id", "player_name", "player_nickname", "match_id", "team_name"]
    ]
    event, *_ = parser.event(match_id)

    # First sub index for each team
    def first_sub(team):
        subs = event.loc[
            (event["type_name"] == "Substitution") &
            (event["team_name"] == team)
        ]
        if subs.empty:
            return event["index"].max() + 1   # no sub → use all events
        return int(subs.iloc[0]["index"])

    sub1 = first_sub(team1)
    sub2 = first_sub(team2)

    df_pass1 = build_pass_df(event, lineup, team1, sub1)
    df_pass2 = build_pass_df(event, lineup, team2, sub2)

    scatter1 = build_scatter(df_pass1)
    scatter2 = build_scatter(df_pass2)
    lines1   = build_lines(df_pass1)
    lines2   = build_lines(df_pass2)

    # ── Visual setup ──────────────────────────────────────────────────────────
    BG_COLOR   = "#0D1117"   # near-black — Athletic-style dark canvas
    GRID_COLOR = "#2A2D3E"   # subtle pitch lines

    pitch = VerticalPitch(
        pitch_type="statsbomb",
        pitch_color=BG_COLOR,
        line_color=GRID_COLOR,
        linewidth=1.2,
        goal_type="box",
        corner_arcs=True,
    )

    fig, axs = pitch.grid(
        ncols=2,
        figheight=12,
        axis=False,
        endnote_height=0.04,
        title_height=0.08,
        title_space=0.02,
        endnote_space=0.01,
    )
    fig.set_facecolor(BG_COLOR)

    # Draw both networks
    draw_network(axs["pitch"][0], pitch, scatter1, lines1, team1)
    draw_network(axs["pitch"][1], pitch, scatter2, lines2, team2)

    # ── Panel titles ──────────────────────────────────────────────────────────
    def panel_title(ax, team_name, n_passes):
        c = TEAM_COLORS.get(team_name, {}).get("primary", "#CCCCCC")
        ax.text(
            0.5, 1.02, team_name,
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=13, fontweight="bold",
            color=c,
        )
        ax.text(
            0.5, 0.975, f"{n_passes} completed passes (before 1st sub)",
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=8,
            color="#A0A8B8",
        )

    panel_title(axs["pitch"][0], team1, len(df_pass1))
    panel_title(axs["pitch"][1], team2, len(df_pass2))

    # ── Figure title & subtitle ───────────────────────────────────────────────
    if home_team == LEVERKUSEN:
        score_str = f"{score_home}–{score_away}"
        matchup   = f"{LEVERKUSEN}  {score_str}  {away_team}"
    else:
        score_str = f"{score_home}–{score_away}"
        matchup   = f"{home_team}  {score_str}  {away_team}"

    axs["title"].text(
        0.5, 0.70,
        matchup,
        ha="center", va="center",
        fontsize=18, fontweight="bold",
        color="#EAEAEA",
        transform=axs["title"].transAxes,
    )
    axs["title"].text(
        0.5, 0.18,
        f"Bundesliga · {match_date}  |  Pass networks up to first substitution",
        ha="center", va="center",
        fontsize=9,
        color="#7A8499",
        transform=axs["title"].transAxes,
    )
    axs["title"].set_facecolor(BG_COLOR)

    # ── Endnote ───────────────────────────────────────────────────────────────
    axs["endnote"].text(
        0.99, 0.5, "Data: StatsBomb Open Data",
        ha="right", va="center",
        fontsize=7.5, color="#555E72",
        transform=axs["endnote"].transAxes,
    )
    axs["endnote"].set_facecolor(BG_COLOR)

    plt.tight_layout(pad=0.4)
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# 4.  INTERACTIVE ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser  = Sbopen()
    matches = get_season_matches(parser)

    # Build a quick reference dict: canonical_opponent → list of match rows
    opp_to_rows: dict[str, list] = {}
    for _, row in matches.iterrows():
        opp = row["away_team_name"] if row["home_team_name"] == LEVERKUSEN \
              else row["home_team_name"]
        opp_to_rows.setdefault(opp, []).append(row)

    print("\n" + "═" * 60)
    print("  Bayer Leverkusen 2023-24 Bundesliga Pass Networks")
    print("═" * 60)
    print(f"  {len(matches)} matches loaded from StatsBomb Open Data\n")

    while True:
        raw = input(
            "Enter opponent name (or 'list' to see all, 'quit' to exit): "
        ).strip()

        if raw.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if raw.lower() == "list":
            print("\nOpponents in the 2023-24 season:")
            for name in sorted(opp_to_rows.keys()):
                n = len(opp_to_rows[name])
                tag = "(2 matches)" if n == 2 else ""
                print(f"  • {name} {tag}")
            print()
            continue

        canonical = resolve_opponent_name(raw)

        if canonical is None:
            print(
                f"\n  ✗  '{raw}' doesn't match any 2023-24 Bundesliga club.\n"
                f"     Tip: type 'list' to see valid opponent names, or check\n"
                f"     your spelling (e.g. 'Wolfsburg', 'Bayern Munich').\n"
            )
            continue

        if canonical not in opp_to_rows:
            print(
                f"\n  ✗  {canonical!r} was not found in Leverkusen's 2023-24\n"
                f"     StatsBomb fixture list. They may not have played or the\n"
                f"     data may not be available.\n"
            )
            continue

        rows = opp_to_rows[canonical]

        # If two matches exist, let the user pick one
        if len(rows) == 2:
            print(f"\n  Leverkusen played {canonical} twice:")
            for i, row in enumerate(rows, 1):
                venue = "Home" if row["home_team_name"] == LEVERKUSEN else "Away"
                date  = str(row["match_date"])[:10]
                sh, sa = int(row["home_score"]), int(row["away_score"])
                print(f"    [{i}] {venue}  {date}  {row['home_team_name']} {sh}–{sa} {row['away_team_name']}")

            while True:
                choice = input("  Pick a match [1 / 2]: ").strip()
                if choice in ("1", "2"):
                    selected_row = rows[int(choice) - 1]
                    break
                print("  Please enter 1 or 2.")
        else:
            selected_row = rows[0]

        plot_match_networks(selected_row)


if __name__ == "__main__":
    main()
