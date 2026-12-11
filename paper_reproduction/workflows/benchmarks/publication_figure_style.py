"""Shared typography for HGB-ST manuscript figure generation."""
import matplotlib as mpl
from matplotlib import font_manager


def apply_publication_font():
    # Fail visibly if Times New Roman is unavailable; never silently mix fonts.
    for weight,style in [('normal','normal'),('bold','normal'),('normal','italic')]:
        font_manager.findfont(font_manager.FontProperties(family='Times New Roman',
                              weight=weight,style=style),fallback_to_default=False)
    mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],
                         'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
                         'font.weight':'normal','axes.labelweight':'normal',
                         'figure.titleweight':'bold','axes.titleweight':'normal'})
