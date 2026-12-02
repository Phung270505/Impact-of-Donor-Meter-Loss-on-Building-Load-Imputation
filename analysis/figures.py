from energy_gap.publication.common import *
import ast
import base64
from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
from uuid import uuid4
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zlib


# Page names follow the expanded manuscript; the EASR artwork keeps its existing stems.
DRAWIO_FIGURES = {"fig2": "fig01_intervention", "fig5": "fig03_model_information"}
DRAWIO_FORMATS = ("png", "tiff", "pdf", "svg", "jpg")


def place_export(source, destination):
    # The temporary export directory can have a private Windows ACL.
    staged = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, staged)
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def drawio_pages(source, artwork):
    model = ET.parse(source).getroot()
    pages = {}
    for page in model.findall("diagram"):
        title = page.get("name")
        if title not in artwork:
            continue
        if title in pages:
            raise ValueError(f"Duplicate draw.io page: {title}")
        graph = page.find("mxGraphModel")
        if graph is None and page.text:
            graph = ET.fromstring(unquote(zlib.decompress(base64.b64decode(page.text), -15).decode("utf-8")))
            page.text = None
            page.append(graph)
        if graph is None or graph.tag != "mxGraphModel":
            raise ValueError(f"Missing draw.io graph on page {title}")
        pages[title] = page
    if pages.keys() != artwork.keys():
        raise ValueError(f"Missing draw.io pages: {sorted(artwork.keys() - pages.keys())}")
    return model, pages


def export_drawio(source, destination, artwork=DRAWIO_FIGURES, formats=DRAWIO_FORMATS):
    """Export the named pages without modifying the authors' editable artwork."""
    from PIL import Image

    executable = shutil.which("draw.io") or shutil.which("drawio") or (
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "draw.io/draw.io.exe"
    )
    if not Path(executable).is_file():
        raise FileNotFoundError("Draw.io Desktop is required to refresh the diagram artwork")
    model, pages = drawio_pages(source, artwork)

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="drawio-", dir=destination) as temp:
        stage = Path(temp)
        for label, stem in artwork.items():
            page = pages[label]
            graph = page.find("mxGraphModel")
            graph.set("background", "#ffffff")
            for cell in graph.findall(".//mxCell"):
                if cell.get("value") and cell.get("vertex") == "1":
                    style_text = cell.get("style", "")
                    style_parts = [part for part in style_text.split(";") if part and not part.startswith("fontFamily=")]
                    cell.set("style", ";".join([*style_parts, "fontFamily=Arial"]) + ";")
                    if stem == "fig03_model_information":
                        value = cell.get("value").replace("&nbsp;</span><span", "</span><br/><span")
                        cell.set("value", value)
            single_page = ET.Element("mxfile", model.attrib)
            single_page.append(page)
            input_path = stage / f"{label}.drawio"
            ET.ElementTree(single_page).write(input_path, encoding="utf-8", xml_declaration=True)
            for extension, options in (
                ("png", ["--width", "2100", "--border", "10"]),
                ("pdf", ["--crop", "--border", "10"]),
                ("svg", ["--border", "10"]),
            ):
                if extension not in formats and extension != "png":
                    continue
                output = stage / f"{stem}.{extension}"
                subprocess.run(
                    [str(executable), "--export", "--format", extension, "--output", str(output),
                     *options, str(input_path)],
                    check=True, timeout=90,
                )
                if not output.is_file() or output.stat().st_size == 0:
                    raise RuntimeError(f"Draw.io export did not produce {output.name}")
            with Image.open(stage / f"{stem}.png") as exported:
                art = Image.new("RGB", exported.size, "white")
                rendered = exported.convert("RGBA")
                art.paste(rendered, mask=rendered.getchannel("A"))
            art.save(stage / f"{stem}.png", dpi=(300, 300))
            art.save(stage / f"{stem}.tiff", dpi=(300, 300), compression="tiff_lzw")
            art.save(stage / f"{stem}.jpg", dpi=(300, 300), quality=95)
        for stem in artwork.values():
            for extension in formats:
                name = f"{stem}.{extension}"
                place_export(stage / name, destination / name)


def drawio_provenance(source, artwork=DRAWIO_FIGURES):
    _, pages = drawio_pages(source, artwork)
    return {
        "pages": artwork,
        "page_sha256": {name: sha256(ET.canonicalize(ET.tostring(page, encoding="unicode"),
                                                    strip_text=True).encode("utf-8")).hexdigest()
                        for name, page in pages.items()},
        "raster_dpi": 300,
    }


def build(r, shared, dest):
    plt, _ = style()
    b=pd.read_csv(shared/'benchmark.csv');fig,axs=plt.subplots(1,2,figsize=(6.5,2.8),layout='constrained')
    x=np.arange(3);axs[0].bar(x-.18,b.empirical_sources,.36,label='Empirical sources',color='#0072b2');axs[0].bar(x+.18,b.controlled_units,.36,label='Controlled units',color='#d55e00')
    axs[0].set_xticks(x,b.year);axs[0].set_ylabel('Evaluation units');axs[0].legend(frameon=False,fontsize=7)
    axs[1].bar(x,b.top_two_share*100,color='#009e73');axs[1].set_xticks(x,b.year);axs[1].set_ylim(0,100);axs[1].set_ylabel('Top-two empirical target share (%)')
    save_figure(fig,dest,'fig02_composition')
    grid=pd.read_csv(r/'power_grid.csv');sel=grid[(grid.year==2023)&grid.condition.str.startswith('support-')]
    models=['linear','xgboost','saits','brits'];fig,axs=plt.subplots(1,4,figsize=(6.8,2.8),layout='constrained')
    for ax,m in zip(axs,models):
        g=sel[sel.model==m].copy();g['loss']=g.condition.str.extract(r'(\d+)$').astype(int)
        a=g.pivot_table(index='gap_hours',columns='loss',values='nmae').sort_index();im=ax.imshow(a,aspect='auto',cmap='viridis',vmin=0,vmax=float(sel[sel.model.isin(models)].nmae.max()))
        ax.set_xticks(range(len(a.columns)),a.columns);ax.set_yticks(range(len(a)),a.index.astype(int));ax.set_title(DISPLAY[m]);ax.set_xlabel('Support loss (%)')
        for i in range(len(a)):
            for j in range(len(a.columns)):
                rgb=im.cmap(im.norm(a.iloc[i,j]))[:3]
                ink='black' if np.dot(rgb,[.2126,.7152,.0722])>.52 else 'white'
                ax.text(j,i,f'{a.iloc[i,j]:.2f}',ha='center',va='center',color=ink,fontsize=7)
    axs[0].set_ylabel('Gap (h)');fig.colorbar(im,ax=list(axs),label='nMAE',shrink=.65);save_figure(fig,dest,'fig04_power_grid')
    d=pd.read_csv(r/'donor_power.csv');d['ci95']=d.ci95.map(ast.literal_eval)
    d=d[d.point_model.isin(['linear','xgboost','saits','brits'])].sort_values(['year','point_model'])
    fig,ax=plt.subplots(figsize=(6.2,3.8))
    for k,v in enumerate(d.itertuples()):
        color={'linear':'#777','xgboost':'#0072b2','saits':'#cc79a7','brits':'#009e73'}[v.point_model]
        ax.errorbar(v.difference,k,xerr=[[max(0,v.difference-v.ci95[0])],[max(0,v.ci95[1]-v.difference)]],fmt='o',ms=4,color=color)
    ax.set_yticks(range(len(d)),[f'{v.year} {DISPLAY[v.point_model]}' for v in d.itertuples()]);ax.axvline(0,color='black',lw=.7);ax.invert_yaxis();ax.set_xlabel('Matched minus random donor loss in nMAE\nPositive: matched donor loss is worse');fig.tight_layout();save_figure(fig,dest,'fig05_donor_effects')
    q=pd.read_csv(r/'influence.csv');q=q[(q.year==2023)&(q.model=='brits')];fig,axs=plt.subplots(1,2,figsize=(6.5,2.7),layout='constrained')
    for (key,g),color in zip(q.groupby('excluded_dimension'),['#0072b2','#d55e00']):axs[0].plot(np.sort(g.effect),label=key.replace('_',' '),color=color)
    axs[0].axhline(0,color='black',lw=.7);axs[0].set_xlabel('Sorted leave-one-cluster-out estimate');axs[0].set_ylabel('BRITS donor effect (nMAE)');axs[0].legend(frameon=False,fontsize=7)
    comparison=read_json(r/'softimpute_iterations/complete.json')
    vals=[comparison['convergence_50']*100,comparison['convergence_500']*100];labels=['50 iterations','500 iterations']
    axs[1].bar(labels,vals,color=['#777','#009e73']);axs[1].set_ylim(0,100);axs[1].set_ylabel('SoftImpute converged calls (%)');save_figure(fig,dest,'fig06_robustness')
