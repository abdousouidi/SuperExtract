"""Offline unit and integration tests for benchmarks/external_eval.py."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import shutil
import tarfile

import pymupdf
import pytest

from benchmarks.external_eval import (
    _heading_f1_section_number_agnostic,
    author_f1,
    detect_external_clis,
    discover_external_documents,
    doi_match,
    parse_arxiv_tex_ground_truth,
    parse_pmc_jats_ground_truth,
    rel_bound_rate,
    run_external_eval,
    title_similarity,
)


def _make_simple_pdf(pdf_path: Path, lines_by_page: list[list[str]]) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for lines in lines_by_page:
            page = doc.new_page(width=612, height=792)
            y = 72.0
            for txt in lines:
                page.insert_text((72.0, y), txt, fontsize=11)
                y += 18.0
        doc.save(str(pdf_path))
    finally:
        doc.close()


def test_parse_pmc_jats_ground_truth_full_features(tmp_path: Path) -> None:
    nxml = tmp_path / "PMC9999999.nxml"
    nxml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:mml="http://www.w3.org/1998/Math/MathML"
         xmlns:xlink="http://www.w3.org/1999/xlink">
  <front>
    <article-meta>
      <article-id pub-id-type="pmc">9999999</article-id>
      <article-id pub-id-type="doi">10.1038/s41598-024-00001-x</article-id>
      <title-group>
        <article-title>Thermal Metrology of Epitaxial Carbide Membranes</article-title>
      </title-group>
      <contrib-group>
        <contrib contrib-type="author">
          <name><surname>Müller</surname><given-names>Hans</given-names></name>
        </contrib>
        <contrib contrib-type="author">
          <string-name>Alice O'Connor</string-name>
        </contrib>
      </contrib-group>
      <abstract>
        <p>Epitaxial SiC-12 films achieved thermal conductivity of 14.5 W/mK at 300 K.</p>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1">
      <title>1. Introduction</title>
      <p>Prior calorimetric benchmarks reported diffusion coefficients near 2.5&#x00d7;10<sup>-5</sup> cm<sup>2</sup>/s in porous scaffolds<sup><xref ref-type="bibr" rid="CR1">1</xref></sup> and stable films[<xref ref-type="bibr" rid="CR2">2</xref>].</p>
      <sec id="s1_1">
        <title>1.1 Transport Formulation</title>
        <p>Fourier heat flux obeys <disp-formula><alternatives><tex-math>$q = -k \\nabla T$</tex-math><mml:math><mi>q</mi><mo>=</mo><mo>-</mo><mi>k</mi><mo>∇</mo><mi>T</mi></mml:math><graphic xlink:href="eq1.png"/></alternatives></disp-formula> across all thin-film samples.</p>
      </sec>
    </sec>
    <sec id="s2">
      <title>2. Results</title>
      <p>Measured reaction enthalpy was -42.8 kJ/mol at 2.4 MPa operating pressure (<xref ref-type="bibr" rid="CR3">3</xref>).</p>
      <table-wrap id="T1">
        <label>Table 1</label>
        <caption><p>Calorimetric enthalpy and selectivity across catalyst supports.</p></caption>
        <table>
          <thead>
            <tr>
              <th rowspan="2">Catalyst</th>
              <th colspan="2">Operando Metrics</th>
            </tr>
            <tr>
              <th>Enthalpy (kJ/mol)</th>
              <th>Selectivity (%)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Pt1-CeO<sub>2</sub></td>
              <td>-42.8</td>
              <td>96.4</td>
            </tr>
            <tr>
              <td>Pd1-Al<sub>2</sub>O<sub>3</sub></td>
              <td>-36.5</td>
              <td>91.2</td>
            </tr>
          </tbody>
        </table>
      </table-wrap>
      <table-wrap id="T2">
        <label>Table 2</label>
        <caption><p>Rasterized supplementary table image.</p></caption>
        <graphic xlink:href="tab2.png"/>
      </table-wrap>
    </sec>
  </body>
  <back>
    <ref-list>
      <ref id="CR1"><mixed-citation>Smith A. J. (2022) Heat Transport, 10.1000/abc.</mixed-citation></ref>
      <ref id="CR2"><mixed-citation>Doe J. (2023) Carbide Films.</mixed-citation></ref>
      <ref id="CR3"><mixed-citation>Lee K. (2024) Single-Atom Catalysis.</mixed-citation></ref>
    </ref-list>
  </back>
</article>
""",
        encoding="utf-8",
    )

    gt = parse_pmc_jats_ground_truth(nxml)
    assert gt["doc_id"] == "PMC9999999"
    assert gt["suite"] == "pmc_oa"
    assert gt["pmcid"] == "PMC9999999"
    assert gt["doi"] == "10.1038/s41598-024-00001-x"
    assert gt["authors"] == ["Hans Müller", "Alice O'Connor"]
    assert gt["headings"] == [
        [1, "Thermal Metrology of Epitaxial Carbide Membranes"],
        [2, "Abstract"],
        [2, "1. Introduction"],
        [3, "1.1 Transport Formulation"],
        [2, "2. Results"],
    ]
    assert gt["image_only_table_count"] == 1
    assert len(gt["tables"]) == 1
    assert gt["tables"][0][0] == [
        "Catalyst",
        "Operando Metrics: Enthalpy (kJ/mol)",
        "Operando Metrics: Selectivity (%)",
    ]
    assert gt["tables"][0][1][0] == "Pt1-CeO₂"
    assert gt["citations"] == ["[1]", "[2]", "[3]"]
    assert gt["reference_count"] == 3
    assert gt["si_gt_source"] == "publisher_xml_source"
    assert gt["relational_measurements"] == []
    # Formula from <alternatives> must be rendered once, not twice
    assert gt["reference_text"].count("∇ T") == 1
    assert "[[2]]" not in gt["reference_text"]
    assert any(abs(q["value"] - 14.5) < 1e-6 and q["unit"] == "W/mK" for q in gt["si_quantities"])
    assert any(abs(q["value"] - (-42.8)) < 1e-6 for q in gt["si_quantities"])


def test_parse_arxiv_tex_ground_truth_multifile_tar(tmp_path: Path) -> None:
    bundle = tmp_path / "source.tar.gz"
    main_tex = r"""\documentclass{article}
\usepackage{siunitx,booktabs,tabularx}
\newcommand{\sampleid}{NbTi-42}
\title{Superconducting Magnetization of \textbf{\sampleid} Wires}
\author{Hans M\"uller \thanks{ETH Zurich} \and Alice O'Connor}
\begin{document}
\maketitle
\begin{abstract}
Composite \sampleid\ strands delivered critical conductivity of \qty{18.4 \pm 0.5}{\watt\per\metre\kelvin}.
% \qty{999}{K} comment line must not enter ground truth!
\end{abstract}
\input{sections/results}
\bibliographystyle{plain}
\bibliography{refs}
\end{document}
"""
    results_tex = r"""\section{Cryogenic Transport}
\subsection{Thermal Profile}
Steady cooling operated across \qtyrange{4.2}{77.0}{\kelvin} under \qty{2.5}{\milli\tesla} bias~\cite{alpha,beta}.
\begin{table}[h]
\caption{Critical transport summary.}
\begin{tabularx}{\textwidth}{lrr}
\toprule
& \multicolumn{2}{c}{Transport Properties} \\
\cmidrule(lr){2-3}
Sample & Conductivity (W/mK) & Field (mT) \\
\midrule
\sampleid & 18.4 & 2.5 \\
Nb3Sn-08 & 21.0 & 4.0 \\
\bottomrule
\end{tabularx}
\end{table}
"""
    main_bbl = r"""\begin{thebibliography}{2}
\bibitem{alpha} H. Mueller, Phys. Rev. B, 2022, doi: 10.1103/PhysRevB.105.014501.
\bibitem{beta} A. O'Connor, IEEE Trans. Appl. Supercond., 2023.
\end{thebibliography}
"""
    with tarfile.open(bundle, "w:gz") as tf:
        for name, content in (
            ("main.tex", main_tex),
            ("sections/results.tex", results_tex),
            ("main.bbl", main_bbl),
            ("../escape.tex", r"\section{Evil}"),
        ):
            data = content.encode("utf-8")
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    gt = parse_arxiv_tex_ground_truth(bundle, doc_id="arxiv_test_01")
    assert gt["doc_id"] == "arxiv_test_01"
    assert gt["suite"] == "arxiv"
    assert "NbTi-42" in gt["title"]
    assert len(gt["authors"]) == 2
    assert gt["headings"] == [
        [1, "Superconducting Magnetization of NbTi-42 Wires"],
        [2, "Abstract"],
        [2, "Cryogenic Transport"],
        [3, "Thermal Profile"],
    ]
    assert len(gt["tables"]) == 1
    assert gt["tables"][0][0] == [
        "Sample",
        "Transport Properties: Conductivity (W/mK)",
        "Transport Properties: Field (mT)",
    ]
    assert gt["tables"][0][1] == ["NbTi-42", "18.4", "2.5"]
    assert gt["citations"] == ["[1]", "[2]"]
    assert gt["reference_count"] == 2
    assert gt["si_gt_source"] == "arxiv_latex_source"
    assert gt["relational_measurements"] == []
    assert "999" not in gt["reference_text"]
    assert "Evil" not in gt["reference_text"]
    assert any(abs(q["value"] - 18.4) < 1e-6 for q in gt["si_quantities"])
    assert any(abs(q["value"] - 2.5) < 1e-6 for q in gt["si_quantities"])


def test_parse_arxiv_single_gz_and_pdf_rejection(tmp_path: Path) -> None:
    tex = r"""\documentclass{article}
\title{Single Gzipped Article}
\begin{document}
\section{Measurements}
Bulk resistivity stayed at 12.5 $\mu\Omega\cdot$cm throughout testing.
\end{document}
"""
    gz_path = tmp_path / "single.tex.gz"
    gz_path.write_bytes(gzip.compress(tex.encode("utf-8")))
    gt = parse_arxiv_tex_ground_truth(gz_path, doc_id="gz_01")
    assert gt["title"] == "Single Gzipped Article"
    assert gt["source_format"] == "gz"
    assert gt["headings"][1] == [2, "Measurements"]

    pdf_only = tmp_path / "pdf_only_source"
    pdf_only.write_bytes(b"%PDF-1.7\n%not latex source\n")
    with pytest.raises(ValueError, match="PDF-only"):
        parse_arxiv_tex_ground_truth(pdf_only)


def test_scholarly_metadata_scorers() -> None:
    assert title_similarity("Thermal Metrology of SiC", "thermal metrology of sic") == 1.0
    assert title_similarity(None, "Something") == 0.0
    assert title_similarity("Something", None) is None

    f1 = author_f1(
        ["Hans Muller", "O'Connor, Alice J."],
        ["Müller, Hans", "Alice OConnor"],
    )
    assert f1 is not None and f1 == pytest.approx(1.0)
    assert author_f1(["Nobody"], []) is None
    assert author_f1([], ["Jane Doe"]) == 0.0

    assert doi_match("https://doi.org/10.1038/S41598-024-00001-X.", "doi: 10.1038/s41598-024-00001-x") == 1.0
    assert doi_match("10.1000/wrong", "10.1000/right") == 0.0
    assert doi_match(None, "") is None

    assert rel_bound_rate([{"entity": "SiC", "property_name": "k"}, {"entity": None, "property_name": "k"}]) == 0.5
    assert rel_bound_rate([]) is None


def test_harvester_regressions_pmc_articleset_orcid_affil_circ_and_headings(tmp_path: Path) -> None:
    # 1. <pmc-articleset> wrapper (returned by NCBI efetch.fcgi)
    wrapped_nxml = tmp_path / "wrapped.nxml"
    wrapped_nxml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<pmc-articleset>
  <article>
    <front>
      <article-meta>
        <article-id pub-id-type="pmc">1234567</article-id>
        <title-group><article-title>Wrapped OA Paper</article-title></title-group>
        <abstract><p>Specific heat measured 420.0 J/(kg·K) across tests.</p></abstract>
      </article-meta>
    </front>
    <body>
      <sec><title>Methods</title><p>Reactor held 3.0 MPa pressure.</p></sec>
    </body>
  </article>
</pmc-articleset>
""",
        encoding="utf-8",
    )
    pmc_gt = parse_pmc_jats_ground_truth(wrapped_nxml)
    assert pmc_gt["title"] == "Wrapped OA Paper"
    assert [2, "Methods"] in pmc_gt["headings"]
    assert any(abs(q["value"] - 3.0) < 1e-6 and q["unit"] == "MPa" for q in pmc_gt["si_quantities"])

    # 2. Wild arXiv: \orcidlink, \affiliation postal codes ("9 YL"), \circ, unresolved \citet
    wild_tex = tmp_path / "wild.tex"
    wild_tex.write_text(
        r"""\documentclass{revtex4-2}
\title{Muon Flux and \circ Angle Study}
\author{F.D. Amaro\orcidlink{0000-0001-7315-0550}, E. Baracchini\orcidlink{0000-0003-4686-128X}}
\affiliation{High Energy Lab, 9 YL, Postal 179 A, Brookhaven NY}
\begin{document}
\maketitle
\affiliation{Fermi National Accelerator Laboratory, 7 RH, Batavia IL}
\section{Introduction}
Zenith bin $0\text{-}18^\circ$ spanned $18^{\circ}$ to $30\circ$ following Zhang~\citet{Zhang_2015}.
\begin{table}
\begin{tabular}{lr}
Zenith & Value \\
0--18^\circ & 5.4 \pm 1.2 \\
18--30^{\circ} & 4.8 \pm 1.1 \\
\end{tabular}
\end{table}
\end{document}
""",
        encoding="utf-8",
    )
    ax_gt = parse_arxiv_tex_ground_truth(wild_tex, doc_id="wild_01")
    assert ax_gt["authors"] == ["F.D. Amaro", "E. Baracchini"]
    assert "orcidlink" not in " ".join(ax_gt["authors"])
    assert "YL" not in {q["unit"] for q in ax_gt["si_quantities"]}
    assert "RH" not in {q["unit"] for q in ax_gt["si_quantities"]}
    assert "179" not in ax_gt["reference_text"]
    assert "0–18°" in ax_gt["tables"][0][1][0]
    assert "irc" not in ax_gt["reference_text"]
    assert "ZhangZhang_2015" not in ax_gt["reference_text"]

    # 3. Stylesheet-invariant heading matching (Arabic 1 / Roman I. / subsections)
    pred_md = "# Muon Flux and Angle Study\n\n## I. INTRODUCTION\n\n### 1.1 Transport Formulation\n\n## Conclusions\n"
    refs = [[1, "Muon Flux and Angle Study"], [2, "Introduction"], [3, "Transport Formulation"], [2, "Conclusions"]]
    h_res = _heading_f1_section_number_agnostic(pred_md, refs)
    assert h_res["f1"] == 1.0
    assert h_res["level_accuracy"] == 1.0

    # 4. Europe PMC XML <ref-list> nested inside <body>/<sec> + has_body=False guard in discover
    epmc_sec_ref = tmp_path / "epmc_sec_ref.nxml"
    epmc_sec_ref.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front><article-meta><title-group><article-title>Sec Ref Test</article-title></title-group></article-meta></front>
  <body>
    <sec><title>References</title>
      <ref-list>
        <ref id="CR1"><mixed-citation>Alpha J. 2024 UniqueCitationTokenOne.</mixed-citation></ref>
        <ref id="CR2"><mixed-citation>Beta K. 2025 UniqueCitationTokenTwo.</mixed-citation></ref>
      </ref-list>
    </sec>
  </body>
</article>
""",
        encoding="utf-8",
    )
    epmc_gt = parse_pmc_jats_ground_truth(epmc_sec_ref)
    assert epmc_gt["has_body"] is True
    assert epmc_gt["reference_count"] == 2
    assert epmc_gt["reference_text"].count("UniqueCitationTokenOne") == 1
    assert epmc_gt["reference_text"].count("UniqueCitationTokenTwo") == 1

    # Abstract-only XML skipped cleanly by discover_external_documents
    disc_dir = tmp_path / "disc_corpus"
    abs_only_dir = disc_dir / "pmc" / "PMC0000099"
    abs_only_dir.mkdir(parents=True, exist_ok=True)
    _make_simple_pdf(abs_only_dir / "article.pdf", [["Page 1 text", "Body absent from XML"]])
    (abs_only_dir / "article.nxml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<article><front><article-meta><title-group><article-title>Front Only</article-title></title-group></article-meta></front></article>""",
        encoding="utf-8",
    )
    assert discover_external_documents(disc_dir, refresh_gt=True) == []


def test_external_eval_end_to_end_offline_and_sidecar_hybrid(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "external_corpus"
    out_dir = tmp_path / "results"

    # 1. Offline PMC OA fixture (JATS + synthetic PDF + Docling sidecar JSON)
    pmc_dir = corpus_dir / "pmc" / "PMC0000001"
    pmc_dir.mkdir(parents=True, exist_ok=True)
    nxml_path = pmc_dir / "article.nxml"
    nxml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front>
    <article-meta>
      <article-id pub-id-type="pmc">0000001</article-id>
      <article-id pub-id-type="doi">10.1234/superextract.2026.01</article-id>
      <title-group><article-title>Thermal Conductivity Metrology of Epitaxial Silicon Carbide</article-title></title-group>
      <contrib-group>
        <contrib contrib-type="author"><name><surname>Vance</surname><given-names>Elena</given-names></name></contrib>
      </contrib-group>
      <abstract><p>SiC-NW thermal conductivity reached 12.5 ± 0.3 W/mK at 300 K with substrate thickness of 42.0 µm.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1">
      <title>1. Experimental Measurements</title>
      <p>SiC-NW thermal conductivity reached 12.5 ± 0.3 W/mK at 300 K with substrate thickness of 42.0 µm [1, 2].</p>
      <table-wrap id="T1">
        <label>Table 1</label>
        <caption><p>Benchmark solid thermal conductivity.</p></caption>
        <table>
          <thead><tr><th>Material</th><th>Conductivity (W/mK)</th><th>Density (g/cm³)</th></tr></thead>
          <tbody>
            <tr><td>Cu-OFHC</td><td>398.0</td><td>8.96</td></tr>
            <tr><td>Si-Mono</td><td>148.0</td><td>2.33</td></tr>
          </tbody>
        </table>
      </table-wrap>
    </sec>
  </body>
</article>
""",
        encoding="utf-8",
    )
    _make_simple_pdf(
        pmc_dir / "article.pdf",
        [
            [
                "Thermal Conductivity Metrology of Epitaxial Silicon Carbide",
                "Elena Vance",
                "DOI: 10.1234/superextract.2026.01",
                "1. Experimental Measurements",
                "SiC-NW thermal conductivity reached 12.5 ± 0.3 W/mK at 300 K with substrate thickness of 42.0 µm [1, 2].",
                "Table 1: Benchmark solid thermal conductivity.",
                "Cu-OFHC conductivity 398.0 W/mK density 8.96 g/cm³.",
            ]
        ],
    )
    fixture_docling = Path("benchmarks/fixtures/docling_sample.json")
    if fixture_docling.is_file():
        shutil.copy2(fixture_docling, pmc_dir / "article.docling.json")

    # 2. Offline arXiv fixture (.tex + matching PDF)
    ax_dir = corpus_dir / "arxiv" / "2601_00001v1"
    ax_dir.mkdir(parents=True, exist_ok=True)
    (ax_dir / "main.tex").write_text(
        r"""\documentclass{article}
\title{Offline ArXiv Magnetics Note}
\author{Marcus Chen}
\begin{document}
\section{Setup}
A 4.5 mT bias field sustained steady sample temperature of 295 K during runs.
\begin{table}[h]
\begin{tabular}{lr}
Sample & Magnetization (A/m) \\
FeCo-1 & 1420.0 \\
FeCo-2 & 980.0 \\
\end{tabular}
\end{table}
\end{document}
""",
        encoding="utf-8",
    )
    _make_simple_pdf(
        ax_dir / "paper.pdf",
        [
            [
                "Offline ArXiv Magnetics Note",
                "Marcus Chen",
                "1. Setup",
                "A 4.5 mT bias field sustained steady sample temperature of 295 K during runs.",
                "FeCo-1 magnetization 1420.0 A/m; FeCo-2 magnetization 980.0 A/m.",
            ]
        ],
    )

    payload = run_external_eval(
        corpus_dir=corpus_dir,
        out_dir=out_dir,
        extractors=["pymupdf", "superextract_v1"],
        include_external_clis=False,
        timeout=90,
    )

    assert payload["doc_count"] == 2
    assert set(payload["suites"].keys()) == {"pmc_oa", "arxiv", "macro_external"}
    assert "docling" in payload["external_clis"]
    assert detect_external_clis() == payload["external_clis"]

    se_macro = payload["suites"]["macro_external"]["extractors"]["superextract_v1"]["macro_metrics"]
    assert se_macro["error_count"] == 0
    assert se_macro["page_provenance"] == 1.0
    assert se_macro["bbox_provenance"] == 1.0
    assert (out_dir / "external_eval_results.json").is_file()
    assert (out_dir / "EXTERNAL_EVAL_REPORT.md").is_file()
    assert (out_dir / "external_eval_table.tex").is_file()

    if fixture_docling.is_file():
        sidecars = payload["sidecar_hybrids"]
        assert len(sidecars) == 2
        raw_sc = next(s for s in sidecars if s["mode"].startswith("Raw"))
        hyb_sc = next(s for s in sidecars if s["mode"].startswith("Hybrid"))
        assert raw_sc["rel_bound_rate"] is None
        assert hyb_sc["rel_bound_rate"] is not None and hyb_sc["rel_bound_rate"] > 0.5
