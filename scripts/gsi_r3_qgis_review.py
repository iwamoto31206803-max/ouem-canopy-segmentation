"""Create and check the two private QGIS projects in a fresh QGIS GUI session.

Launch with QGIS --code and OUEM_GSI_R3_ROOT set to the private pilot directory.
This file runs in QGIS Python, independently of the segmentation environment.
"""
import json
import os
from pathlib import Path

from qgis.PyQt.QtCore import QSize, QTimer
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    Qgis, QgsColorRampShader, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsFillSymbol,
    QgsMapRendererParallelJob, QgsMapSettings, QgsPalettedRasterRenderer, QgsProject, QgsRasterLayer,
    QgsRasterShader, QgsRectangle,
    QgsReferencedRectangle, QgsSingleBandPseudoColorRenderer, QgsVectorLayer,
)
from qgis.utils import iface

CANDIDATES = ('d7-2472', 'd7-3296', 'd6-0700')
CRS = QgsCoordinateReferenceSystem('EPSG:6677')


def raster(path, name, project):
    layer = QgsRasterLayer(str(path), name, 'gdal')
    if not layer.isValid() or layer.crs() != CRS or (layer.width(), layer.height()) != (560, 560):
        raise ValueError(f'Invalid delivery grid for {name}')
    project.addMapLayer(layer)
    return layer


def style_mask(layer):
    classes = QgsPalettedRasterRenderer.Class
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, [
        classes(0, QColor(0, 0, 0, 0), 'Background'),
        classes(1, QColor(50, 250, 100, 115), 'Canopy'),
    ]))


def style_probability(layer):
    ramp = QgsColorRampShader(0, 1)
    ramp.setColorRampItemList([
        QgsColorRampShader.ColorRampItem(value, QColor(color), f'{value:g}')
        for value, color in [(0, '#292461'), (0.5, '#b14f91'), (1, '#f8e64c')]
    ])
    shader = QgsRasterShader(0, 1)
    shader.setRasterShaderFunction(ramp)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    renderer.setClassificationMin(0)
    renderer.setClassificationMax(1)
    renderer.setOpacity(0.72)
    layer.setRenderer(renderer)


def capture(project, path, layers, extent):
    # Render the same GUI project layers on a fixed square canvas without
    # racing the interactive canvas's asynchronous layer refresh and repaint.
    settings = QgsMapSettings()
    settings.setDestinationCrs(CRS)
    settings.setTransformContext(project.transformContext())
    settings.setBackgroundColor(QColor('#323232'))
    settings.setOutputSize(QSize(720, 720))
    settings.setLayers(layers)
    settings.setExtent(extent)
    job = QgsMapRendererParallelJob(settings)
    job.start()
    job.waitForFinished()
    if job.errors() or not job.renderedImage().save(str(path)):
        raise ValueError(f'QGIS render failed for {path.name}')


def make_city(root, output, city):
    project = QgsProject.instance()
    project.clear()
    project.setCrs(CRS)
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    folder = root/'prepared'/city
    rgb = raster(folder/'rgb.tif', 'GSI RGB · processed', project)
    display = {}
    for candidate in CANDIDATES:
        files = root/'predictions'/candidate/city
        if not files.is_dir() and candidate == 'd6-0700':
            continue
        mask = raster(files/'mask.tif', f'{candidate} mask', project)
        probability = raster(files/'probability.tif', f'{candidate} probability', project)
        style_mask(mask)
        style_probability(probability)
        if mask.extent() != rgb.extent() or probability.extent() != rgb.extent():
            raise ValueError(f'QGIS layer extent mismatch for {candidate}')
        for layer, nodata in ((mask, 255), (probability, -9999)):
            provider = layer.dataProvider()
            if not provider.sourceHasNoDataValue(1) or provider.sourceNoDataValue(1) != nodata:
                raise ValueError(f'QGIS NoData mismatch for {candidate}')
        display[candidate] = (mask, probability)
    aoi = QgsVectorLayer(str(folder/'r3_aoi.geojson'), 'OUEM R3 AOI', 'ogr')
    manifest = json.loads((folder/'scene.json').read_text(encoding='utf-8'))
    if not aoi.isValid() or aoi.featureCount() != 1:
        raise ValueError('R3 footprint layer failed to open')
    geometry = next(aoi.getFeatures()).geometry()
    geometry.transform(QgsCoordinateTransform(aoi.crs(), CRS, project))
    bounds = geometry.boundingBox()
    corners = (bounds.xMinimum(), bounds.yMinimum(), bounds.xMaximum(), bounds.yMaximum())
    if any(abs(a-b) > 0.01 for a, b in zip(corners, manifest['aoi'])):
        raise ValueError('QGIS R3 extent differs from OUEM bounds')
    aoi.renderer().setSymbol(QgsFillSymbol.createSimple(
        dict(style='no', outline_color='#ffd34f', outline_width='0.4')))
    project.addMapLayer(aoi)
    canvas = iface.mapCanvas()
    canvas.setCanvasColor(QColor('#323232'))
    canvas.setDestinationCrs(CRS)
    extent = QgsRectangle(rgb.extent())
    extent.scale(1.04)
    capture(project, output/f'{city}-rgb.png', [aoi, rgb], extent)
    for candidate, (mask, probability) in display.items():
        capture(project, output/f'{city}-{candidate}-mask.png', [aoi, mask, rgb], extent)
        capture(project, output/f'{city}-{candidate}-probability.png', [aoi, probability, rgb], extent)
        project.layerTreeRoot().findLayer(mask.id()).setItemVisibilityChecked(candidate == 'd7-2472')
        project.layerTreeRoot().findLayer(probability.id()).setItemVisibilityChecked(False)
    canvas.setLayers([aoi, display['d7-2472'][0], rgb])
    canvas.setExtent(extent)
    canvas.refresh()
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(canvas.extent(), CRS))
    project_file = output/f'{city}.qgz'
    if not project.write(str(project_file)):
        raise ValueError('QGIS project save failed')
    bounds = rgb.extent()
    return dict(status='PASS', layers=2*len(display)+2, candidates=list(display),
                bbox_6677=[bounds.xMinimum(), bounds.yMinimum(), bounds.xMaximum(), bounds.yMaximum()])


def main():
    root = Path(os.environ['OUEM_GSI_R3_ROOT']).resolve()
    output = Path(os.environ.get('OUEM_GSI_R3_QGIS_OUTPUT', root/'qgis')).resolve()
    output.mkdir()
    record = dict(status='HOLD', version=Qgis.QGIS_VERSION, sites={})
    try:
        for city in ('komae', 'kunitachi'):
            record['sites'][city] = make_city(root, output, city)
        record['status'] = 'PASS'
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        record['error'] = f'{type(error).__name__}: {error}'
    finally:
        with (output/'status.json').open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)


QTimer.singleShot(0, main)
