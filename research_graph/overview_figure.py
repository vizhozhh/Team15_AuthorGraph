"""Export the final-corpus overview figure for the report and presentation."""

from textwrap import fill, wrap


def write_overview_figure(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    topics = summary["topics"]
    focus = summary["focus"]
    if not topics or not focus:
        return
    bg, ink, muted, accent = "#f5f7f5", "#172d35", "#50636b", "#13776d"
    fig = plt.figure(figsize=(11, 10.6), facecolor=bg)
    fig.text(0.055, 0.95, "Xu hướng và cộng đồng nghiên cứu", fontsize=26, color=ink, fontweight="bold")
    older = "–".join(str(y) for y in summary["baseline_years"])
    recent = "–".join(str(y) for y in summary["recent_years"])
    fig.text(0.055, 0.914, f"Mẫu arXiv  •  {older} ({summary['baseline_total']:,} bài) so với "
             f"{recent} ({summary['recent_total']:,} bài)", fontsize=11, color=muted)
    fig.text(0.055, 0.861, f"Tỷ trọng tăng mạnh nhất   ·   Chủ đề có ít nhất {summary['minimum']} bài gần đây",
             fontsize=14, fontweight="bold", color=ink)
    ax = fig.add_axes([0.28, 0.565, 0.66, 0.272], facecolor=bg)
    values = [100 * r["share_change"] for r in topics]
    bars = ax.barh(range(len(topics)), values, height=.58, color=[accent] + ["#62ada4"] * (len(topics) - 1))
    ax.set_yticks(list(range(len(topics))), [r["topic"] for r in topics], fontsize=10, color=ink)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.23)
    ax.set_xlabel("Thay đổi tỷ trọng (điểm phần trăm)", color=muted, fontsize=9)
    ax.tick_params(axis="both", length=0, labelcolor=muted)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce5e1", linewidth=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(value + max(values) * .025, bar.get_y() + bar.get_height() / 2,
                f"+{value:.2f}", va="center", color=ink, fontweight="bold", fontsize=9)
    fig.text(0.055, 0.502, f"{len(topics)} chủ đề hiển thị bao phủ {summary['visible_distinct_papers']:,}/"
             f"{summary['recent_labeled_papers']:,} bài gần đây có chủ đề  ({summary['paper_coverage']:.1%}).",
             color=muted, fontsize=10.3)
    fig.text(0.055, 0.451, f"Từ {focus['topic_name']} đến các cộng đồng", fontsize=16, color=ink, fontweight="bold")
    ax2 = fig.add_axes([0.05, 0.085, 0.9, 0.34], facecolor=bg)
    ax2.set_axis_off()
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    xs = [.105, .37, .645, .88]
    names = ["Chủ đề", "Bài báo đại diện", "Tác giả", "Cộng đồng Louvain"]
    for x, name in zip(xs, names):
        ax2.text(x, .94, name, ha="center", va="center", fontsize=10, fontweight="bold", color=muted)
    colors = ["#cfece5", "#e7edee", "#e0eaf7", "#f9e3cb"]

    def box(x, y, label, color):
        ax2.text(x, y, label, color=ink, ha="center", va="center", fontsize=8.1,
                 linespacing=1.2, bbox={"boxstyle": "round,pad=.52", "facecolor": color, "edgecolor": "none"},
                 zorder=3)

    def arrow(start, end):
        ax2.annotate("", xy=end, xytext=start,
                     arrowprops={"arrowstyle": "-|>", "color": "#7c9499", "lw": 1, "mutation_scale": 8},
                     zorder=1)

    paths = focus["paths"]
    by_group = {g["community_id"]: g["relevant_papers"] for g in focus["groups"]}
    for i, path in enumerate(paths):
        y = .81 - .154 * i
        title_lines = wrap(path["title"], width=30, max_lines=2, placeholder="…")
        arrow((.244, y), (.176, .495))
        arrow((.565, y), (.495, y))
        arrow((.722, y), (.79, y))
        box(xs[1], y, "\n".join([*title_lines, path["paper_id"]]), colors[1])
        box(xs[2], y, fill(path["author"], 19), colors[2])
        box(xs[3], y, f"Cộng đồng {path['group']}\n{by_group[path['group']]} bài", colors[3])
    box(xs[0], .495, fill(focus["topic_name"], 14), colors[0])
    fig.text(0.055, 0.064, f"{len(focus['nodes'])} nút và {len(focus['edges'])} cạnh bằng chứng. "
             f"Các cộng đồng hiển thị có {focus['covered_distinct_papers']}/{focus['topic_papers']} bài về chủ đề.", fontsize=10, color=muted)
    fig.text(0.055, 0.036, "Tỷ trọng tính trên mẫu arXiv. Năm cuối có thể chưa đầy đủ.", fontsize=9.4, color=muted)
    fig.savefig(output / "research_overview.png", dpi=180, facecolor=bg)
    plt.close(fig)
