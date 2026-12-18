"Étape 04 : fusion des données et contrôle de base_v2.csv. Fichier unique."""
# ============================================================================
# PARTIE 1 : Fusion des sources : ENAB, climat, pédologie, NDVI (script autonome)
# Fichier d'origine : 04_Fusion_Donnees/SCRIPT_FUSION_Donnees_Python.py
# ============================================================================
def partie_1_fusion():
    """Partie 1 : Fusion des sources : ENAB, climat, pédologie, NDVI (script autonome)."""
    """
    SCRIPT DE FUSION DE DONNÉES - Projet Mémoire Kirimiro
    Auteur: Viateur ITANGIVYIZA
    Date: Octobre 2026

    Ce script fusionne toutes les sources de données (ENAB, Climat, Pédologie, NDVI)
    en une seule TABLE_MAÎTRE prête pour l'analyse exploratoire et le Machine Learning.

    USAGE:
      python SCRIPT_FUSION_Donnees_Python.py

    PRÉREQUIS:
      - Fichiers d'entrée dans le même dossier:
        * ENAB_Kirimiro_Haricot.csv
        * ENAB_Kirimiro_Maïs.csv
        * Climat_Kirimiro_Saisonnier.csv
        * Donnees_Pedologiques_Kirimiro.csv
        * NDVI_Kirimiro_Saisonnier.csv (optionnel)
    """

    import pandas as pd
    import numpy as np
    import os
    from datetime import datetime

    # ===============================================================================
    # CONFIGURATION
    # ===============================================================================

    # Dossier d'entrée (où sont les fichiers bruts)
    INPUT_DIR = "./"
    OUTPUT_DIR = "./"

    # Fichiers d'entrée (à adapter selon tes noms exacts)
    FILE_ENAB_HARICOT = "ENAB_Kirimiro_Haricot.csv"
    FILE_ENAB_MAIS = "ENAB_Kirimiro_Maïs.csv"
    FILE_CLIMAT = "Climat_Kirimiro_Saisonnier.csv"
    FILE_PEDOLOGIE = "Donnees_Pedologiques_Kirimiro.csv"
    FILE_NDVI = "NDVI_Kirimiro_Saisonnier.csv"  # Optionnel

    # Fichiers de sortie
    FILE_OUTPUT_CSV = "TABLE_MAITRESSE_Kirimiro.csv"
    FILE_OUTPUT_XLSX = "TABLE_MAITRESSE_Kirimiro.xlsx"
    FILE_RAPPORT = "Rapport_Fusion.txt"

    # ===============================================================================
    # FONCTIONS UTILITAIRES
    # ===============================================================================

    def log(message, report_list=None):
        """Affiche et enregistre un message."""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
        if report_list is not None:
            report_list.append(message)

    def charger_fichier(nom_fichier, dir_path):
        """Charge un fichier CSV avec gestion d'erreurs."""
        chemin = os.path.join(dir_path, nom_fichier)
        try:
            df = pd.read_csv(chemin)
            return df, True
        except FileNotFoundError:
            return None, False
        except Exception as e:
            print(f"ERREUR en chargeant {nom_fichier}: {e}")
            return None, False

    # ===============================================================================
    # MAIN - FUSION
    # ===============================================================================

    def main():
        report = []
        log("=" * 80)
        log("DÉBUT DE LA FUSION DE DONNÉES", report)
        log("=" * 80, report)

        # 1. CHARGER LES FICHIERS
        # ─────────────────────────
        log("\n[ÉTAPE 1] Chargement des fichiers bruts...", report)

        enab_haricot, ok1 = charger_fichier(FILE_ENAB_HARICOT, INPUT_DIR)
        enab_mais, ok2 = charger_fichier(FILE_ENAB_MAIS, INPUT_DIR)
        climat, ok3 = charger_fichier(FILE_CLIMAT, INPUT_DIR)
        pedologie, ok4 = charger_fichier(FILE_PEDOLOGIE, INPUT_DIR)
        ndvi, ok5 = charger_fichier(FILE_NDVI, INPUT_DIR)

        if not (ok1 and ok2 and ok3 and ok4):
            log("❌ ERREUR: Fichiers essentiels manquants! Arrêt.", report)
            return report

        log(f"✓ ENAB Haricot: {len(enab_haricot)} lignes", report)
        log(f"✓ ENAB Maïs: {len(enab_mais)} lignes", report)
        log(f"✓ Climat: {len(climat)} lignes", report)
        log(f"✓ Pédologie: {len(pedologie)} lignes", report)
        if ok5:
            log(f"✓ NDVI: {len(ndvi)} lignes (optionnel - TROUVÉ)", report)
        else:
            log("⚠ NDVI: non trouvé (optionnel - CONTINUER SANS)", report)

        # 2. FUSION 1 - Haricot + Maïs
        # ────────────────────────────
        log("\n[ÉTAPE 2] Fusion 1: Haricot + Maïs...", report)
        try:
            # Renommer la colonne de rendement dans maïs pour éviter confusion
            enab_mais_renamed = enab_mais.rename(
                columns={'Rendement_Maïs_kg_ha': 'Rendement_Maïs_kg_ha'}
            )
            enab_mais_renamed = enab_mais_renamed.rename(
                columns={'Rendement_Maïs_kg_ha': 'Rendement_Maïs_kg_ha'}
            )

            fusion1 = enab_haricot.merge(
                enab_mais,
                on=['Année', 'Saison', 'Zone_Agro'],
                how='inner',
                suffixes=('', '_mais')
            )
            log(f"✓ Fusion 1 complète: {len(fusion1)} lignes", report)
        except Exception as e:
            log(f"❌ ERREUR Fusion 1: {e}", report)
            return report

        # 3. FUSION 2 - Ajouter Climat
        # ─────────────────────────────
        log("\n[ÉTAPE 3] Fusion 2: Ajouter données climatiques...", report)
        try:
            fusion2 = fusion1.merge(
                climat,
                on=['Année', 'Saison'],
                how='left'  # left join car climat est l'année/saison, pas zone
            )
            log(f"✓ Fusion 2 complète: {len(fusion2)} lignes", report)
            missing_climat = fusion2[fusion2['Temp_moy_C'].isna()].shape[0]
            if missing_climat > 0:
                log(f"⚠ {missing_climat} valeurs manquantes de climat", report)
        except Exception as e:
            log(f"❌ ERREUR Fusion 2: {e}", report)
            return report

        # 4. FUSION 3 - Ajouter Pédologie
        # ────────────────────────────────
        log("\n[ÉTAPE 4] Fusion 3: Ajouter données pédologiques...", report)
        try:
            # Préparation: renommer Zone_Agro dans pédologie s'il a un autre nom
            if 'AEZ_Zone_Agroecologique' in pedologie.columns:
                pedologie = pedologie.rename(columns={'AEZ_Zone_Agroecologique': 'Zone_Agro'})

            fusion3 = fusion2.merge(
                pedologie,
                on='Zone_Agro',
                how='left'  # left join pour ne pas perdre de données
            )
            log(f"✓ Fusion 3 complète: {len(fusion3)} lignes", report)
            missing_pedologie = fusion3[fusion3['pH_moyen'].isna()].shape[0] if 'pH_moyen' in fusion3.columns else 0
            if missing_pedologie > 0:
                log(f"⚠ {missing_pedologie} valeurs manquantes de pédologie", report)
        except Exception as e:
            log(f"❌ ERREUR Fusion 3: {e}", report)
            return report

        # 5. FUSION 4 - Ajouter NDVI (optionnel)
        # ──────────────────────────────────────
        if ok5:
            log("\n[ÉTAPE 5] Fusion 4: Ajouter données NDVI...", report)
            try:
                table_maitresse = fusion3.merge(
                    ndvi,
                    on=['Année', 'Saison', 'Zone_Agro'],
                    how='left'  # left join car NDVI optionnel
                )
                log(f"✓ Fusion 4 complète: {len(table_maitresse)} lignes", report)
                missing_ndvi = table_maitresse[table_maitresse['NDVI_moyen'].isna()].shape[0] if 'NDVI_moyen' in table_maitresse.columns else 0
                if missing_ndvi > 0:
                    log(f"⚠ {missing_ndvi} valeurs manquantes de NDVI", report)
            except Exception as e:
                log(f"❌ ERREUR Fusion 4: {e}", report)
                table_maitresse = fusion3
                log("⚠ Continuation SANS NDVI", report)
        else:
            table_maitresse = fusion3

        # 6. NETTOYAGE ET TRI
        # ──────────────────
        log("\n[ÉTAPE 6] Nettoyage et tri...", report)

        # Supprimer les lignes où les rendements sont manquants
        initial_rows = len(table_maitresse)
        table_maitresse = table_maitresse.dropna(subset=['Rendement_Haricot_kg_ha', 'Rendement_Maïs_kg_ha'])
        final_rows = len(table_maitresse)
        if initial_rows > final_rows:
            log(f"⚠ {initial_rows - final_rows} lignes supprimées (rendement manquant)", report)

        # Tri par Année, Saison, Zone
        table_maitresse = table_maitresse.sort_values(['Année', 'Saison', 'Zone_Agro'])
        log(f"✓ Nettoyage complété: {len(table_maitresse)} lignes finales", report)

        # 7. STATISTIQUES DESCRIPTIVES
        # ────────────────────────────
        log("\n[ÉTAPE 7] Statistiques descriptives...", report)
        log(f"Rendement Haricot - Min: {table_maitresse['Rendement_Haricot_kg_ha'].min():.1f}, Max: {table_maitresse['Rendement_Haricot_kg_ha'].max():.1f}, Moyenne: {table_maitresse['Rendement_Haricot_kg_ha'].mean():.1f}", report)
        log(f"Rendement Maïs    - Min: {table_maitresse['Rendement_Maïs_kg_ha'].min():.1f}, Max: {table_maitresse['Rendement_Maïs_kg_ha'].max():.1f}, Moyenne: {table_maitresse['Rendement_Maïs_kg_ha'].mean():.1f}", report)

        # 8. VÉRIFICATIONS
        # ────────────────
        log("\n[ÉTAPE 8] Vérifications qualité...", report)

        # Vérification 1: NaN critiques
        critical_cols = ['Rendement_Haricot_kg_ha', 'Rendement_Maïs_kg_ha', 'Zone_Agro', 'Année', 'Saison']
        nan_count = table_maitresse[critical_cols].isna().sum().sum()
        if nan_count == 0:
            log("✓ Aucun NaN dans colonnes critiques", report)
        else:
            log(f"❌ {nan_count} NaN trouvés dans colonnes critiques!", report)

        # Vérification 2: Contrôle structure (Année, Saison, Zone)
        groupes = table_maitresse.groupby(['Année', 'Saison']).size()
        log(f"✓ Nombre de zones par (Année, Saison):", report)
        for (annee, saison), count in groupes.items():
            log(f"   {annee} Saison {saison}: {count} zones", report)

        # 9. EXPORT
        # ─────────
        log("\n[ÉTAPE 9] Export des résultats...", report)
        try:
            chemin_csv = os.path.join(OUTPUT_DIR, FILE_OUTPUT_CSV)
            table_maitresse.to_csv(chemin_csv, index=False)
            log(f"✓ CSV exporté: {chemin_csv}", report)

            # Export XLSX optionnel
            chemin_xlsx = os.path.join(OUTPUT_DIR, FILE_OUTPUT_XLSX)
            table_maitresse.to_excel(chemin_xlsx, index=False, sheet_name='Table_Maître')
            log(f"✓ XLSX exporté: {chemin_xlsx}", report)
        except Exception as e:
            log(f"❌ ERREUR export: {e}", report)
            return report

        # 10. RAPPORT FINAL
        # ─────────────────
        log("\n" + "=" * 80, report)
        log("✅ FUSION TERMINÉE AVEC SUCCÈS!", report)
        log("=" * 80, report)
        log(f"\nRÉSULTAT FINAL:", report)
        log(f"  • Nombre de lignes: {len(table_maitresse)}", report)
        log(f"  • Nombre de colonnes: {len(table_maitresse.columns)}", report)
        log(f"  • Années couverts: {sorted(table_maitresse['Année'].unique())}", report)
        log(f"  • Saisons: {sorted(table_maitresse['Saison'].unique())}", report)
        log(f"  • Zones agroécologiques: {sorted(table_maitresse['Zone_Agro'].unique())}", report)

        # Sauvegarder le rapport
        chemin_rapport = os.path.join(OUTPUT_DIR, FILE_RAPPORT)
        with open(chemin_rapport, 'w', encoding='utf-8') as f:
            f.write("\n".join(report))
        log(f"\nRapport sauvegardé: {chemin_rapport}", report)

        return report

    # ===============================================================================
    # EXÉCUTION
    # ===============================================================================

    if __name__ == "__main__":
        rapport = main()

        print("\n\n📊 TABLE MAÎTRE PRÊTE POUR ANALYSIS!")
        print("Fichiers générés:")
        print(f"  1. {FILE_OUTPUT_CSV} (données brutes)")
        print(f"  2. {FILE_OUTPUT_XLSX} (aperçu avec graphiques)")
        print(f"  3. {FILE_RAPPORT} (rapport détaillé)")
        print("\nProchaines étapes:")
        print("  • Analyse exploratoire (EDA)")
        print("  • Préparation features (normalisation, encodage)")
        print("  • Entraînement modèles ML")
        print("  • Analyse SHAP pour explicabilité")


# ============================================================================
# PARTIE 2 : Contrôle de la base fusionnée base_v2.csv (notebook converti)
# Fichier d'origine : 04_Fusion_Donnees/1_verification_base.py
# ============================================================================
def partie_2_verification_base():
    """Partie 2 : Contrôle de la base fusionnée base_v2.csv (notebook converti)."""
    # Fichier généré à partir de final/memoire_github_v3/04_Fusion_Donnees/1_verification_base.ipynb (cellules de code et commentaires de cellules markdown).
    #!/usr/bin/env python
    # coding: utf-8

    # # Vérification de la base fusionnée
    # 
    # Contrôles de `base_v2.csv` avant modélisation : dimensions, couverture par campagne, valeurs manquantes, observations exclues et rendements remplacés. Ce notebook ne modifie pas la base.

    # In[1]:


    import pandas as pd
    d = pd.read_csv("base_v2.csv")
    print(d.shape)
    d.head()


    # ## Couverture : campagnes, provinces, saisons, cultures

    # In[2]:


    print(d.campagne.value_counts().sort_index().to_string())
    print()
    print(d.groupby(["culture", "saison"]).size().to_string())
    print("provinces :", d.province.nunique())


    # ## Valeurs manquantes par colonne

    # In[3]:


    d.isna().sum().to_string()


    # ## Observations exclues et rendements remplacés

    # In[4]:


    print(d.motif_exclusion.fillna("retenue").value_counts().to_string())
    print()
    print(d.groupby("culture")["remplace"].sum().to_string())


    # ## Cohérence du rendement retenu et du rendement publié

    # In[5]:


    ecart = (d.rdt_retenu - d.rdt_source).abs()
    print("observations avec rendement retenu différent du publié :", int((ecart > 1e-6).sum()))
    print(d.loc[ecart > 1e-6, ["campagne","province","saison","culture","rdt_source","rdt_retenu","remplace"]].head(10).to_string())


# ============================================================================
# EXÉCUTION : parties dans l'ordre, à lancer depuis le dossier du fichier
# ============================================================================
PARTIES = [
    partie_1_fusion,
    partie_2_verification_base,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
