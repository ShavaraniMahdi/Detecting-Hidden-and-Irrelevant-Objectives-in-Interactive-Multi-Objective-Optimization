"""A small controlled comparison, separate from the paper's evolutionary algorithm."""

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class Plan:
    cost: int
    stockouts: int
    trips: int


def penalty(plan: Plan) -> int:
    """Synthetic planner: each stockout is worth 25 units of delivery cost."""
    return plan.cost + 25 * plan.stockouts


def compare(left: Plan, right: Plan) -> str:
    difference = penalty(left) - penalty(right)
    return "tie" if difference == 0 else ("left" if difference < 0 else "right")


def survey() -> dict[str, str]:
    """Change one quantity at a time, keeping the other two fixed."""
    baseline = Plan(cost=100, stockouts=2, trips=4)
    answers = {}
    for field in fields(baseline):
        name = field.name
        alternative = replace(baseline, **{name: getattr(baseline, name) + 1})
        answers[name] = compare(baseline, alternative)
    return answers


def main() -> None:
    model = {"cost", "trips"}
    observed = {key for key, choice in survey().items() if choice != "tie"}
    print("Potentially hidden:", ", ".join(sorted(observed - model)))
    print("Possibly irrelevant:", ", ".join(sorted(model - observed)))
    a, b = Plan(100, 2, 4), Plan(115, 0, 4)
    print("Planner prefers:", {"left": "A", "right": "B", "tie": "tie"}[compare(a, b)])


if __name__ == "__main__":
    main()
