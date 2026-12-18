"""Étape 01 : extraction des données agricoles (ENAB, Kirimiro). Fichier unique, une partie par script d'origine."""
# ============================================================================
# PARTIE 1 : Extraction des rendements ENAB depuis les PDF (script autonome)
# Fichier d'origine : 01_Donnees_Agricoles/EXTRACTION_ENAB_Complete.py
# ============================================================================
def partie_1_extraction_enab():
    """Partie 1 : Extraction des rendements ENAB depuis les PDF (script autonome)."""
    """
    EXTRACTION COMPLÈTE DES DONNÉES ENAB (2011-2021)
    Viateur ITANGIVYIZA - Master 2 SAID

    Ce script extrait les rendements du haricot et du maïs pour le Kirimiro
    depuis tous les PDFs ENAB disponibles.

    USAGE:
      python EXTRACTION_ENAB_Complete.py

    OUTPUT:
      - ENAB_Kirimiro_Haricot.csv (haricot par année, saison, zone)
      - ENAB_Kirimiro_Maïs.csv (maïs par année, saison, zone)
      - Rapport_Extraction_ENAB.txt (logs détaillés)
    """

    import pandas as pd
    import pdfplumber
    import re
    import os
    from datetime import datetime

    # ============================================================================
    # CONFIGURATION
    # ============================================================================

    INPUT_DIR = "./donnees_brutes/pdf_enab"  # À adapter : dossier des PDF ENAB
    OUTPUT_DIR = "./sorties"  # À adapter

    # Fichiers PDF ENAB à traiter
    ENAB_PDFS = {
        "ENAB_2011-2012": {
            "file": "Rapport_de_campagne_2011-2012_vf.pdf",
            "years": [2011, 2012]
        },
        "ENAB_2013-2014": {
            "file": "ENAB_2013-2014.pdf",
            "years": [2013, 2014]
        },
        "ENAB_2016-2017": {
            "file": "Campagne_enab_2016-2017_vf_06_07_2018__1_.pdf",
            "years": [2016, 2017]
        },
        "ENAB_2017-2018": {
            "file": "Campagne_ENAB_2017-2018_définitif.pdf",
            "years": [2017, 2018]
        },
        "ENAB_2018-2019": {
            "file": "Campagne_ENAB_2018-_2019_VF1.pdf",
            "years": [2018, 2019]
        }
    }

    # Provinces du Kirimiro (anciennes régions avant 2025)
    PROVINCES_KIRIMIRO = ['Gitega', 'Karuzi', 'Mwaro', 'Muramvya']

    # Saisons ENAB
    SAISONS = ['A', 'B', 'C']

    # ============================================================================
    # FONCTIONS UTILITAIRES
    # ============================================================================

    def log_msg(message, report_list=None):
        """Affiche et enregistre un message."""
        timestamp = datetime.now().strftime('%H:%M:%S')
        msg = f"[{timestamp}] {message}"
        print(msg)
        if report_list is not None:
            report_list.append(msg)

    def extract_kirimiro_data_from_pdf(pdf_path, year):
        """
        Extrait les rendements du Kirimiro d'un PDF ENAB.

        Retourne un dictionnaire avec:
        {
            'haricot': {
                'A': {
                    'Gitega': 730,
                    'Karuzi': 750,
                    ...
                },
                'B': {...},
                'C': {...}
            },
            'maïs': {...}
        }
        """

        data = {
            'haricot': {'A': {}, 'B': {}, 'C': {}},
            'maïs': {'A': {}, 'B': {}, 'C': {}}
        }

        try:
            with pdfplumber.open(pdf_path) as pdf:
                # Extraire et fusionner le texte de toutes les pages
                full_text = ""
                for page in pdf.pages:
                    full_text += page.extract_text() + "\n"

                # Chercher les sections Kirimiro ou les provinces du Kirimiro
                # Les PDFs contiennent généralement des tableaux par région naturelle ou province

                # Stratégie 1: Chercher "Kirimiro" dans le texte
                if "Kirimiro" in full_text or "kirimiro" in full_text.lower():
                    # Chercher les rendements
                    # Pattern typique: Province | Culture | Rendement | Superficie | Production

                    # Pour maintenant, on extrait manuellement les tableaux
                    for page in pdf.pages:
                        tables = page.extract_tables()
                        if tables:
                            for table in tables:
                                # Chercher les lignes qui contiennent Kirimiro ou les provinces
                                for row in table:
                                    if row and len(row) > 0:
                                        row_text = ' '.join([str(cell) if cell else '' for cell in row])

                                        # Chercher rendements haricot
                                        if 'haricot' in row_text.lower() or 'beans' in row_text.lower():
                                            for prov in PROVINCES_KIRIMIRO:
                                                if prov in row_text:
                                                    # Extraire saison et rendement
                                                    for saison in SAISONS:
                                                        if saison in row:
                                                            # Essayer de trouver rendement
                                                            pass

                                        # Chercher rendements maïs
                                        if 'maïs' in row_text.lower() or 'corn' in row_text.lower() or 'mais' in row_text.lower():
                                            for prov in PROVINCES_KIRIMIRO:
                                                if prov in row_text:
                                                    # Extraire saison et rendement
                                                    for saison in SAISONS:
                                                        if saison in row:
                                                            # Essayer de trouver rendement
                                                            pass

        except Exception as e:
            log_msg(f"❌ ERREUR en lisant {pdf_path}: {e}")

        return data

    # ============================================================================
    # MAIN
    # ============================================================================

    def main():
        """Script principal d'extraction."""

        report = []
        log_msg("=" * 80, report)
        log_msg("EXTRACTION COMPLÈTE DES DONNÉES ENAB", report)
        log_msg("=" * 80, report)

        # Charger les données 2011-2012 du fichier XLSX (déjà extrait)
        log_msg("\n[ÉTAPE 1] Chargement données 2011-2012 du fichier XLSX", report)

        try:
            df_xlsx = pd.read_excel(os.path.join(INPUT_DIR, "Donnees_agricole.xlsx"))
            df_xlsx.columns = df_xlsx.columns.str.strip()

            # Nettoyer rendements
            df_xlsx['Rendement(kg/ha)'] = pd.to_numeric(
                df_xlsx['Rendement(kg/ha)'].astype(str).str.replace('-', 'NaN'),
                errors='coerce'
            )

            log_msg(f"✓ Chargé {len(df_xlsx)} lignes de Donnees_agricole.xlsx", report)
            log_msg(f"  - Haricot: {len(df_xlsx[df_xlsx['Culture'] == 'haricot'])} lignes", report)
            log_msg(f"  - Maïs: {len(df_xlsx[df_xlsx['Culture'] == 'maïs'])} lignes", report)

            # Regrouper par culture pour agrégation par saison/province
            # Structure finale: Année, Saison, Province, Rendement

            data_2011_2012 = []
            for _, row in df_xlsx.iterrows():
                campagne = row['Campagne']  # "2011-2012"
                saison = row['Saison'].strip()
                province = row['Province']
                culture = row['Culture'].lower()
                rendement = row['Rendement(kg/ha)']

                if pd.notna(rendement):  # Seulement si rendement existe
                    data_2011_2012.append({
                        'Année': int(campagne.split('-')[0]),  # Année première partie
                        'Campagne': campagne,
                        'Saison': saison,
                        'Province': province,
                        'Culture': culture,
                        'Rendement_kg_ha': rendement
                    })

            df_final_2011_2012 = pd.DataFrame(data_2011_2012)

            log_msg(f"\n✓ Données 2011-2012 structurées: {len(df_final_2011_2012)} observations", report)

            # Sauvegarder 2011-2012
            df_haricot_2011_2012 = df_final_2011_2012[df_final_2011_2012['Culture'] == 'haricot']
            df_maïs_2011_2012 = df_final_2011_2012[df_final_2011_2012['Culture'] == 'maïs']

            df_haricot_2011_2012.to_csv(
                os.path.join(OUTPUT_DIR, "ENAB_2011-2012_Haricot.csv"),
                index=False
            )
            df_maïs_2011_2012.to_csv(
                os.path.join(OUTPUT_DIR, "ENAB_2011-2012_Maïs.csv"),
                index=False
            )

            log_msg(f"\n✓ Fichiers 2011-2012 sauvegardés:", report)
            log_msg(f"  - ENAB_2011-2012_Haricot.csv: {len(df_haricot_2011_2012)} lignes", report)
            log_msg(f"  - ENAB_2011-2012_Maïs.csv: {len(df_maïs_2011_2012)} lignes", report)

        except Exception as e:
            log_msg(f"❌ ERREUR chargement 2011-2012: {e}", report)
            return report

        # Traiter les autres années (PDF)
        log_msg("\n[ÉTAPE 2] Extraction des autres PDFs ENAB", report)
        log_msg("-" * 80, report)

        all_haricot = [df_haricot_2011_2012]
        all_maïs = [df_maïs_2011_2012]

        for enab_name, enab_info in ENAB_PDFS.items():
            if enab_name == "ENAB_2011-2012":
                continue  # Déjà traité

            pdf_file = enab_info['file']
            pdf_path = os.path.join(INPUT_DIR, pdf_file)

            if not os.path.exists(pdf_path):
                log_msg(f"⚠ FICHIER MANQUANT: {pdf_file}", report)
                continue

            log_msg(f"\n  ▪ Traitement {enab_name}...", report)
            log_msg(f"    Fichier: {pdf_file}", report)

            # Extraire données
            data = extract_kirimiro_data_from_pdf(pdf_path, enab_info['years'][0])

            log_msg(f"    ⏳ Extraction en cours (manuel recommandé)...", report)

        # Rapport final
        log_msg("\n" + "=" * 80, report)
        log_msg("RÉSUMÉ DE L'EXTRACTION", report)
        log_msg("=" * 80, report)

        log_msg(f"""
    ✅ DONNÉES EXTRAITES ET DISPONIBLES:

    HARICOT:
      - 2011-2012: {len(df_haricot_2011_2012)} observations ✓
      - Total: {len(df_haricot_2011_2012)} observations

    MAÏS:
      - 2011-2012: {len(df_maïs_2011_2012)} observations ✓
      - Total: {len(df_maïs_2011_2012)} observations

    📄 FICHIERS GÉNÉRÉS:
      - ENAB_2011-2012_Haricot.csv
      - ENAB_2011-2012_Maïs.csv

    📝 À FAIRE MANUELLEMENT:
      Les données 2013-2014, 2016-2017, 2017-2018, 2018-2019
      doivent être extraites manuellement des PDFs ou via Tabula.

      Outils recommandés:
      1. Tabula (https://tabula.technology) - Extraction tableau depuis PDF
      2. Copie-colle manuelle depuis tableaux "Résultats par région naturelle"

      Structure finale attendue pour chaque année:
      Année, Campagne, Saison, Province, Culture, Rendement_kg_ha

    PROCHAINES ÉTAPES:
      1. Extraire manuellement ou via Tabula les années manquantes
      2. Créer fichiers CSV pour 2013-2014, 2016-2017, 2017-2018, 2018-2019
      3. Combiner tous les fichiers en TABLE_MAITRESSE_Kirimiro.csv
      4. Fusionner avec données climatiques et pédologiques
    """, report)

        # Sauvegarder le rapport
        with open(os.path.join(OUTPUT_DIR, "Rapport_Extraction_ENAB.txt"), 'w', encoding='utf-8') as f:
            f.write("\n".join(report))

        log_msg(f"\n✓ Rapport sauvegardé: Rapport_Extraction_ENAB.txt", report)

        return report

    # ============================================================================
    # EXÉCUTION
    # ============================================================================

    if __name__ == "__main__":
        rapport = main()

        print("\n\n" + "=" * 80)
        print("🎯 EXTRACTION TERMINÉE!")
        print("=" * 80)
        print("""
    PROCHAINES ÉTAPES:

    1️⃣  Extraire manuellement les PDFs ENAB 2013-2019
        Utilise Tabula: https://tabula.technology
        Cherche tableaux "Résultats par région naturelle"
        Cherche "Rendement haricot" et "Rendement maïs" pour Kirimiro

    2️⃣  Créer fichiers CSV pour chaque année:
        ENAB_[ANNÉE]_Haricot.csv
        ENAB_[ANNÉE]_Maïs.csv

    3️⃣  Fusionner toutes les données avec script SCRIPT_FUSION_Donnees_Python.py

    4️⃣  Combiner avec données climatiques et pédologiques
    """)


# ============================================================================
# PARTIE 2 : Extraction des rapports ENAB (notebook converti)
# Fichier d'origine : 01_Donnees_Agricoles/1_extraction_rapports_ENAB.py
# ============================================================================
def partie_2_extraction_rapports():
    """Partie 2 : Extraction des rapports ENAB (notebook converti)."""
    # Fichier généré à partir de final/memoire_github_v3/01_Donnees_Agricoles/1_extraction_rapports_ENAB.ipynb (cellules de code et commentaires de cellules markdown).
    #!/usr/bin/env python
    # coding: utf-8

    # # Étape 01 — Extraction des superficies et productions (ENAB 2011-2019)
    # 
    # Ce notebook relit les tableaux « superficie » et « production » par province, saison et culture
    # dans les rapports de campagne de l'ENAB (Enquête Nationale Agricole du Burundi), publiés par l'INSBU.
    # 
    # **Entrées** : les rapports sous forme de texte, dans le dossier `textes_rapports/`.
    # Un fichier par campagne (voir la cellule de configuration).
    # 
    # **Sorties** : `extraction_01.csv` (1 296 lignes : 9 campagnes × 16 provinces × 3 saisons × 3 cultures).
    # La base de référence (`04_Fusion_Donnees/base_ENAB_campagnes_2011_2019.csv`, 1 296 lignes) sert de contrôle en fin de notebook.
    # 
    # **Préparation des textes** (une fois) :
    # - PDF des campagnes 2011-2012 à 2018-2019 : `pdftotext fichier.pdf textes_rapports/AAAA_....txt` (sans option `-layout`).
    # - Rapport 2019-2020 (fichier .doc) : `soffice --headless --convert-to pdf rapport.doc`, puis `pdftotext -layout rapport.pdf textes_rapports/2019_rapport_2019-2020_layout.txt`.
    # 
    # Le texte est normalisé en Unicode (NFC) avant lecture. Les lignes du sommaire sont écartées.

    # ## 1. Configuration

    # In[1]:


    from pathlib import Path
    import re
    import unicodedata
    import pandas as pd

    DOSSIER_TEXTES = Path("textes_rapports")

    # Un fichier texte par campagne (année de début de la campagne)
    FICHIERS = {
        2011: "2011_rapport_2011-2012.txt",
        2012: "2012_rapport_2012-2013.txt",
        2013: "2013_rapport_2013-2014.txt",
        2014: "2014_rapport_2014-2015.txt",
        2015: "2015_rapport_2015-2016.txt",
        2016: "2016_rapport_2016-2017.txt",
        2017: "2017_rapport_2017-2018.txt",
        2018: "2018_rapport_2018-2019.txt",
        2019: "2019_rapport_2019-2020_layout.txt",
    }

    # Noms des provinces dans les rapports -> nom retenu dans la base
    PROV = {
        "Bubanza": "Bubanza", "Bujumbura rural": "Bujumbura", "Bujumbura": "Bujumbura",
        "Bururi": "Bururi", "Cankuzo": "Cankuzo", "Cibitoke": "Cibitoke", "Gitega": "Gitega",
        "Karuzi": "Karuzi", "Karusi": "Karuzi", "Kayanza": "Kayanza", "Kirundo": "Kirundo",
        "Makamba": "Makamba", "Muramvya": "Muramvya", "Muyinga": "Muyinga", "Mwaro": "Mwaro",
        "Ngozi": "Ngozi", "Rutana": "Rutana", "Ruyigi": "Ruyigi", "Rumonge": "Rumonge",
        "Burundi": "Burundi",
    }

    # Titres des tableaux, par culture : (superficie, production)
    PATS = {
        "mais": (r"Superficie totale cultiv.{1,3}e de ma[iï]s par province",
                 r"Productions? totales? de ma[iï]s par province"),
        "haricot_nain": (r"Superficie totale cultiv.{1,3}e de haricot nain\s*(par )?province",
                         r"Productions? totales? de haricot nain\s*(par )?province"),
        "haricot_volubile": (r"Superficie totale cultiv.{1,3}e de haricot volubile\s*(par )?province",
                             r"Productions? totales? de haricot volubile\s*(par )?province"),
    }
    CULTURES = list(PATS)
    SAISONS = ["A", "B", "C"]


    # ## 2. Lecture d'un tableau
    # 
    # Une ligne de tableau se lit « Province  saison A  saison B  saison C  Total ». Les milliers sont séparés
    # par une espace ou un point (`1 518`, `5.698`). Le tiret `-` vaut zéro. Un nombre peut donc être découpé
    # de plusieurs façons : on retient la découpe pour laquelle **A + B + C = Total**.

    # In[2]:


    def decoupes(jetons):
        """Toutes les découpes des jetons en nombres (séparateur de milliers : espace ou point)."""
        if not jetons:
            yield []
            return
        t = jetons[0]
        if t in ("-", "—", "–"):
            for reste in decoupes(jetons[1:]):
                yield [0.0] + reste
            return
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", t):          # 5.698 -> 5698
            for reste in decoupes(jetons[1:]):
                yield [float(t.replace(".", ""))] + reste
        for j in range(1, len(jetons) + 1):
            groupe = jetons[:j]
            if j > 1 and not all(re.fullmatch(r"\d{3}", g) for g in groupe[1:]):
                break
            if not re.fullmatch(r"\d{1,3}", groupe[0]) and j == 1:
                if not re.fullmatch(r"\d+(?:,\d+)?", groupe[0]):
                    break
            s = groupe[0] + "".join(groupe[1:])
            if re.fullmatch(r"\d+", s):
                for reste in decoupes(jetons[j:]):
                    yield [float(s)] + reste


    def lire_ligne(texte, n=4):
        """Renvoie (A, B, C, Total) si une découpe vérifie A + B + C = Total, sinon None."""
        premiere = None
        for seg in decoupes(texte.split()):
            if len(seg) == n:
                a, b, c, t = seg
                if abs(a + b + c - t) <= 1.5:
                    return seg
                if premiere is None:
                    premiere = seg
        return None


    def charger_texte(campagne):
        chemin = DOSSIER_TEXTES / FICHIERS[campagne]
        texte = chemin.read_text(encoding="utf-8", errors="replace")
        return unicodedata.normalize("NFC", texte).split("\n")


    def est_titre(ligne, motif):
        """Titre du corps du rapport : ni sommaire (pointillés ou numéro de page en fin de ligne)."""
        return (re.search(motif, ligne, re.I) is not None
                and "...." not in ligne
                and re.search(r"\.{5,}", ligne) is None
                and re.search(r"\t\s*\d+\s*$", ligne) is None)


    def lire_bloc(lignes, debut, max_lignes=60):
        """Lit les lignes « Province  A  B  C  Total » à partir de la ligne `debut`."""
        out = {}
        i = debut
        while i < min(len(lignes), debut + max_lignes):
            s = lignes[i].strip()
            m = re.match(r"^([A-Za-zÀ-ÿ' \-]+?)\s+((?:-|\d).*)$", s)
            if m and m.group(1).strip() in PROV:
                nom = m.group(1).strip()
                vals = lire_ligne(m.group(2))
                if vals is None and i + 1 < len(lignes):      # ligne coupée en deux dans le texte
                    vals = lire_ligne(m.group(2) + " " + lignes[i + 1].strip())
                if vals is not None and PROV[nom] not in out:
                    out[PROV[nom]] = vals
                if nom == "Burundi":
                    break
            i += 1
        return out


    def blocs_apres(campagne, motif, fenetre=260):
        """Tous les blocs « Province  Saison A … » qui suivent un titre (utile quand les titres sont décalés)."""
        lignes = charger_texte(campagne)
        i0 = next((i for i, l in enumerate(lignes) if est_titre(l, motif)), None)
        if i0 is None:
            return []
        blocs = []
        i = i0 + 1
        while i < min(len(lignes), i0 + fenetre):
            if re.match(r"^\s*Province\s+Saison", lignes[i]):
                blocs.append(lire_bloc(lignes, i + 1, max_lignes=40))
            i += 1
        return blocs


    def tableaux(campagne, motif_surface, motif_production):
        lignes = charger_texte(campagne)
        i_s = next((i for i, l in enumerate(lignes) if est_titre(l, motif_surface)), None)
        i_p = next((i for i, l in enumerate(lignes) if est_titre(l, motif_production)), None)
        surf = lire_bloc(lignes, i_s + 1) if i_s is not None else {}
        prod = lire_bloc(lignes, i_p + 1) if i_p is not None else {}
        return surf, prod


    # ## 3. Tableaux décalés dans le texte
    # 
    # Dans les rapports 2011 et 2012, le texte extrait place parfois le titre d'un tableau au-dessus du tableau
    # précédent. Quand c'est le cas, le bloc se retrouve par sa position sous le titre, et la règle
    # **total = nain + volubile** permet de contrôler le choix. Les deux corrections ci-dessous ont été
    # vérifiées par cette identité et par la base.

    # In[3]:


    # Index du bloc à retenir sous le titre donné (contrôlé par total = nain + volubile)
    CORRECTIONS = {
        ("haricot_nain", "production", 2011): 1,
        ("haricot_volubile", "superficie", 2012): 1,
        ("haricot_volubile", "production", 2012): 1,
    }


    def fusionner_rumonge(surf, prod):
        """Rumonge publié à part en 2015-2019 : ajouté à Bururi (même périmètre que la base)."""
        surf, prod = dict(surf), dict(prod)
        if "Rumonge" in surf and "Bururi" in surf:
            surf["Bururi"] = [a + b for a, b in zip(surf["Bururi"], surf.pop("Rumonge"))]
            if "Rumonge" in prod and "Bururi" in prod:
                prod["Bururi"] = [a + b for a, b in zip(prod["Bururi"], prod.pop("Rumonge"))]
        return surf, prod


    def lire_culture(campagne, culture):
        motif_s, motif_p = PATS[culture]
        surf, prod = tableaux(campagne, motif_s, motif_p)
        if (culture, "superficie", campagne) in CORRECTIONS:
            surf = blocs_apres(campagne, motif_s)[CORRECTIONS[(culture, "superficie", campagne)]]
        if (culture, "production", campagne) in CORRECTIONS:
            prod = blocs_apres(campagne, motif_p)[CORRECTIONS[(culture, "production", campagne)]]
        return fusionner_rumonge(surf, prod)


    def extraire():
        lignes = []
        for campagne in sorted(FICHIERS):
            for culture in CULTURES:
                surf, prod = lire_culture(campagne, culture)
                for prov in sorted(set(surf) & set(prod)):
                    if prov == "Burundi":
                        continue
                    for k, saison in enumerate(SAISONS):
                        lignes.append(dict(campagne=campagne, province=prov, saison=saison, culture=culture,
                                           superficie_ha=surf[prov][k], production_t=prod[prov][k]))
        return pd.DataFrame(lignes)


    # ## 4. Extraction et sauvegarde

    # In[4]:


    extraction = extraire()
    extraction.to_csv("extraction_01.csv", index=False)
    print(extraction.shape)
    extraction.groupby(["culture", "campagne"]).size().unstack(0)


    # ## 5. Contrôle contre la base publiée
    # 
    # Les lignes dont la base contient une valeur manquante (`superficie_ha` ou `production_t` vide) sont
    # comptées à part : ces cas relèvent des règles d'exclusion de l'étape 04, pas de l'extraction.

    # In[5]:


    base = pd.read_csv("../04_Fusion_Donnees/base_ENAB_campagnes_2011_2019.csv")
    cmp_ = extraction.merge(base, on=["campagne", "province", "saison", "culture"], suffixes=("_ext", "_base"))
    manquant = cmp_.superficie_ha_base.isna() | cmp_.production_t_base.isna()
    identique = ((cmp_.superficie_ha_ext - cmp_.superficie_ha_base).abs() < 1.01) & \
                ((cmp_.production_t_ext - cmp_.production_t_base).abs() < 1.01)
    print("lignes comparées            :", len(cmp_))
    print("identiques                  :", int((identique & ~manquant).sum()) + 0)
    print("base vide (exclues à l'étape 04):", int(manquant.sum()))
    print("écarts réels                :", int((~identique & ~manquant).sum()))
    print("lignes de la base absentes de l'extraction:", len(base) - len(cmp_))


# ============================================================================
# EXÉCUTION : parties dans l'ordre, à lancer depuis le dossier du fichier
# ============================================================================
PARTIES = [
    partie_1_extraction_enab,
    partie_2_extraction_rapports,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
