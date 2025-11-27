def create_chunks(data):
    chunks = []
    p = data.get("user_profile", {})
    s = data.get("summaries", {})

    # Profile
    if p:
        chunks.append(
            f"{p.get('name','User')} earns in an {p.get('daily_income_pattern','unknown')} pattern using {p.get('currency','INR')}."
        )

    # Summary
    if s:
        chunks.append(
            f"This month, {p.get('name','User')} earned ₹{s.get('this_month_income_total','0')} and spent ₹{s.get('this_month_expense_total','0')}. Budget usage is {s.get('budget_used_percent','0')}%."
        )

    # Expenses
    for exp in data.get("recent_expenses", []):
        chunks.append(
            f"{p.get('name','User')} spent ₹{exp.get('amount','0')} on {exp.get('category','unknown')} ({exp.get('note','')})."
        )

    # Income
    for inc in data.get("recent_income", []):
        chunks.append(
            f"{p.get('name','User')} earned ₹{inc.get('amount','0')} from {inc.get('source','unknown')}.")

    # Goals
    for g in data.get("goals", []):
        chunks.append(
            f"Goal '{g.get('goalName','') }': target ₹{g.get('targetAmount','0')}, saved ₹{g.get('savedTillNow','0')}, deadline {g.get('deadline','')}."
        )

    # Udhari
    for u in data.get("udhari", []):
        chunks.append(
            f"{p.get('name','User')} has {u.get('type','')} ₹{u.get('amount','0')} with {u.get('person','')} ({u.get('status','')})."
        )

    return chunks
