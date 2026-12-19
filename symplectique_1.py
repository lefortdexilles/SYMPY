
import pandas as pd
import pulp as pl

df = pd.read_excel("reseau.xlsx", sheet_name="Données")

# ==========================================
# PARAMETRES UTILISATEUR
# ==========================================

X = 10_000_000
Y = 10

a = 0
b = 40

proportions = {
    "fx": 20,
    "fy": 50,
    "fz": 30
}

coefficients = {
    "fx": 1.00,
    "fy": 1.00,
    "fz": 0.10
}

nb_scenarios = 5

# ==========================================
# VERIFICATION DES PARAMETRES
# ==========================================

if X <= 0 or Y <= 0 or int(Y) != Y or a > b:
    raise ValueError("Paramètres invalides")

if sum(proportions.values()) != 100:
    raise ValueError("La somme des proportions doit être de 100 %")

if any(p < 0 for p in proportions.values()):
    raise ValueError("Les proportions doivent être positives ou nulles")

if any(Y * p % 100 != 0 for p in proportions.values()):
    raise ValueError("Répartition incompatible avec Y")

effectifs = {
    f: int(Y * p / 100)
    for f, p in proportions.items()
}

# ==========================================
# CALCUL DES ECONOMIES POTENTIELLES
# ==========================================

df["coefficient économie"] = (
    df["format de postes"].map(coefficients)
)

df["économie potentielle"] = (
    df["coût du pays"] * df["coefficient économie"]
)

# ==========================================
# PRESELECTION DES PAYS ELIGIBLES
# ==========================================

dff = df[
    df["score stratégique du pays"].between(a, b)
    & df["format de postes"].isin(proportions)
].reset_index(drop=True)

# ==========================================
# CONSTRUCTION DU MODELE
# ==========================================

model = pl.LpProblem(
    "SYMPLECTIQUE",
    pl.LpMinimize
)

z = pl.LpVariable.dicts(
    "poste",
    dff.index,
    cat="Binary"
)

economies = pl.lpSum(
    dff.loc[i, "économie potentielle"] * z[i]
    for i in dff.index
)

# Fonction objectif

model += economies

# Contrainte budgétaire

model += economies >= X

# Nombre total de postes

model += pl.lpSum(z.values()) == Y

# Contraintes de répartition par format

for f, n in effectifs.items():

    model += pl.lpSum(
        z[i] for i in dff.index
        if dff.loc[i, "format de postes"] == f
    ) == n

# ==========================================
# GENERATION DES SCENARIOS
# ==========================================

scenarios = []
synthese = []

for k in range(nb_scenarios):

    model.solve(pl.PULP_CBC_CMD(msg=False))

    if pl.LpStatus[model.status] != "Optimal":
        break

    selection = [
        i for i in dff.index
        if pl.value(z[i]) > 0.5
    ]

    G = dff.loc[selection].copy()

    G["Scenario"] = f"G{k+1}"

    scenarios.append(G)

    synthese.append({
        "Scenario": f"G{k+1}",
        "Nombre de postes": len(G),
        "Nombre fx": effectifs["fx"],
        "Nombre fy": effectifs["fy"],
        "Nombre fz": effectifs["fz"],
        "Coût total": G["coût du pays"].sum(),
        "Economie totale": G["économie potentielle"].sum(),
        "Score moyen": G["score stratégique du pays"].mean()
    })

    # Exclusion du scénario déjà obtenu

    model += pl.lpSum(
        z[i] for i in selection
    ) <= Y - 1

# ==========================================
# RESTITUTION DES RESULTATS
# ==========================================

if scenarios:

    resultat = pd.concat(scenarios, ignore_index=True)
    resume = pd.DataFrame(synthese)

    print(resume)

    with pd.ExcelWriter("scenarios_symplectique.xlsx") as writer:

        resume.to_excel(
            writer,
            sheet_name="Synthèse",
            index=False
        )

        for k, G in enumerate(scenarios):

            G.to_excel(
                writer,
                sheet_name=f"G{k+1}",
                index=False
            )

else:
    print("Aucun scénario optimal obtenu.")
    print("Statut :", pl.LpStatus[model.status])
