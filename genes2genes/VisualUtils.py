import pandas as pd
import seaborn as sb
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import regex

from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from scipy.stats import zscore
from typing import Union
from . import Main


vega_20 = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a', '#d62728',
            '#ff9896', '#9467bd', '#c5b0d5', '#8c564b', '#c49c94', '#e377c2', '#f7b6d2',
            '#7f7f7f', '#c7c7c7', '#bcbd22', '#dbdb8d', '#17becf', '#9edae5',]

def plot_celltype_barplot(
        adata,
        n_bins: int,
        annotation_colname: str,
        joint_cmap: Union[list, np.ndarray, None] = None,
        plot_cell_counts: bool = False,
        legend: bool = False,
        time_colname: str = 'time',
        legend_title: str = 'cell type compositions',
        FIGSIZE: tuple = (9,1),
    ) -> None:
    """
    Visualise the chosen annotation compositions as a stacked barplot

    Parameters
    ----------
    adata : AnnData
        An AnnData object containing the data.
    n_bins : int
        The number of discrete pseudotime points (or bins).
    annotation_colname : str
        The column name corresponding to annotation in the adata obs.
    joint_cmap : Union[list, np.ndarray, None], default=None
        The mapping from data values to colour space, can be a list or np.ndarray of colours.
        This is used to colour the chosen annotation compositions.
        The default, None, means to use G2G's `vega_20` colours.
    plot_cell_counts : bool, default=False
        Whether to plot a stacked barplot (if True) or percent stacked barplot (if False).
    legend : bool, default=False
        Whether to add a colour legend with matching annotations.
    time_colname : str, default="time"
        The column name corresponding to pseudotime values in the adata obs.
    legend_title : str, default="cell type compositions"
        A string to customise legend title (that matches the selected `annotation_colname` information).
    FIGSIZE : tuple, default=(9,1)
        Set figure dimensions.

    Returns
    ----------
    None
    """

    if(plot_cell_counts):
        normalize = False
    else:
        normalize = 'columns'

    if(joint_cmap is None):
        joint_cmap = vega_20

    vec = adata.obs[time_colname]
    bin_edges = np.linspace(0, 1, num=n_bins)
    bin_ids = np.digitize(vec, bin_edges, right=False) # use right=True if we don't need 1.0 cell to always be a single last bin
    adata.obs['bin_ids'] = bin_ids

    tmp = pd.crosstab(adata.obs[annotation_colname], adata.obs['bin_ids'], normalize=normalize)
    missing_ids = np.setdiff1d(np.arange(1,n_bins+1), np.unique(tmp.columns))
    # adding zero count columns so that all bins are displayed regardless of their 0 counts.
    for i in missing_ids:
        tmp[i] = np.zeros(tmp.shape[0])
    tmp = tmp[sorted(tmp.columns)]
    tmp = tmp.T.plot(kind='bar', stacked=True,color=joint_cmap,grid = False, legend=False, width=0.7,align='edge',figsize=(FIGSIZE[0],FIGSIZE[1]))

    if(legend):
        tmp.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)
    plt.axis('off')

    
def visualize_gene_alignment(
        alignment,
        adata_ref,
        adata_query,
        annotation_colname: str,
        cmap: Union[list, np.ndarray, None] = None,
        annotation_title: str = 'cell type compositions',
        FIGSIZE: tuple = (4,2),
    ) -> None:
    """
    Visualise gene-level alignment in terms of the chosen annotation compositions as percent stacked barplots

    Parameters
    ----------
    alignment
        A G2G AligmentObj object.
    adata_ref : AnnData
        An AnnData object containing the reference data.
    adata_query : AnnData
        An AnnData object containing the query data.
    annotation_colname : str
        The column name corresponding to annotation in the adata obs.
    cmap : Union[list, np.ndarray, None], default=None
        The mapping from data values to colour space, can be a list or np.ndarray of colours.
        This is used to colour the chosen annotation compositions.
        The default, None, means to use G2G's `vega_20` colours.
    annotation_title : str, default="cell type compositions"
        A string to customise annotation title (that matches the selected `annotation_colname` information).
    FIGSIZE : tuple, default=(4,2)
        Set figure dimensions.

    Returns
    ----------
    None
    """
    if(isinstance(alignment,Main.AligmentObj )):
        alignment = alignment.alignment_str

    matched_points_S, matched_points_T = get_matched_time_points(alignment)

    fig = plt.figure(figsize=(FIGSIZE[0], FIGSIZE[1]))
    heights = [1, 1, 1]
    gs = plt.GridSpec(3, 1, height_ratios=heights)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0],sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0],sharex=ax1)
            
    if(cmap is None):
        cmap = vega_20

    plt.subplot(3,1,1)
            
    metaS = pd.crosstab(adata_ref.obs.bin_ids, adata_ref.obs[annotation_colname])
    metaS.apply(lambda x: x*100/sum(x), axis=1).plot(kind='bar',stacked=True,color=cmap, grid = False, legend=False, width=0.7, ax=ax1)
            
    metaT = pd.crosstab(adata_query.obs.bin_ids, adata_query.obs[annotation_colname])
    metaT.apply(lambda x: x*100/sum(x), axis=1).plot(kind='bar',stacked=True,color=cmap, grid = False, legend=False, width=0.7,ax=ax3)
            
    plt.subplot(3,1,2)
    for i in range(len(matched_points_S)):
        S_timebin = matched_points_S[i]
        T_timebin = matched_points_T[i]
        x_vals = [T_timebin+1, S_timebin+1]
        y_vals = [0,1]
        plt.plot(x_vals, y_vals, marker='.', color='black', linewidth=0.5)

    def set_grid_off(ax):
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xticks([])
        ax.xaxis.set_ticks_position('none')
        ax.set_yticks([])
        ax.figure.tight_layout()
        ax.grid(False)

    set_grid_off(ax1); set_grid_off(ax2); set_grid_off(ax3);
    ax1.set_ylabel('Ref', rotation=90)
    ax3.set_ylabel('Query',rotation=90)
    fig.text(0.5, -0.05, 'Pseudotime bins with ' + annotation_title, ha='center')
    ax1.set_title('Alignment w.r.t ' + annotation_title)
    ax3.set_xlabel('Bins')


def get_matched_time_points(
        alignment_str: str,
    ) -> tuple:
    """
    Print matched time points given an alignment string

    Parameters
    ----------
    alignment_str : str
        A G2G alignment string.

    Returns
    ----------
    tuple
        Containing the matched time points from reference and query
    """
    j = 0; i = 0
    FLAG = False
    matched_points_S = []
    matched_points_T = []
    prev_c = ''
    for c in alignment_str:
        if(c=='M'):
            if(prev_c=='W'):
                i=i+1
            if(prev_c=='V'):
                j=j+1
            matched_points_T.append(i)
            matched_points_S.append(j)
            i=i+1
            j=j+1
        elif(c=='W'):
            if(prev_c not in ['W','V']):
                i=i-1
            if(prev_c=='V'):
                i=i-1
                j=j+1
            if(prev_c=='D' and not FLAG):
                FLAG = True
            matched_points_T.append(i)
            matched_points_S.append(j)
            j=j+1
        elif(c=='V'):
            if(prev_c not in ['W','V']):
                j=j-1
            if(prev_c=='W'):
                j=j-1
                i=i+1
            if(prev_c=='I' and not FLAG):
                FLAG = True
            matched_points_T.append(i)
            matched_points_S.append(j)
            i=i+1
        elif(c=='I'):
            if(prev_c=='W'):
                i=i+1
            if(prev_c=='V'):
                j=j+1
            i=i+1
        elif(c=='D'):
            if(prev_c=='W'):
                i=i+1
            if(prev_c=='V'):
                j=j+1
            j=j+1
        prev_c = c
    assert(len(matched_points_S) == len(matched_points_T))
    return matched_points_S, matched_points_T
    

def plotTimeSeries(
        gene: str,
        aligner,
        FIGSIZE: tuple = (15,3),
    ) -> None:
    """
    Plot the interpolated and actual gene expression along pseudotime

    Parameters
    ----------
    gene : str
        A gene symbol.
    aligner
        A G2G RefQueryAligner object.
    FIGSIZE : tuple, default=(15,3)
        Set figure dimensions.

    Returns
    ----------
    None
    """
    al_obj = aligner.results_map[gene]
    plt.subplots(1,3,figsize=(FIGSIZE[0], FIGSIZE[1]))
    plt.subplot(1,3,1)
    plotTimeSeriesAlignment(gene, aligner)

    plt.subplot(1,3,2)
    plotTimeSeriesExpression(gene, aligner, data="query")

    plt.subplot(1,3,3)
    plotTimeSeriesExpression(gene, aligner, data="ref")


def plotTimeSeriesExpression(
        gene: str,
        aligner,
        data: str = "query",
        alpha: float = 0.7,
        size: float = 20,
    ) -> None:
    """
    Plot expression scatter plot along pseudotime in Query or Reference

    Parameters
    ----------
    gene : str
        A gene symbol.
    aligner
        A G2G RefQueryAligner object.
    data : str, default="query"
        Define which data to create scatter plot.
        The default is to plot gene expression from query dataset, else reference is shown.
    alpha : float, default=0.7
        Set the marker alpha blending value, between 0 (transparent) and 1 (opaque).
    size : float, default=20
        Set the marker size.

    Returns
    ----------
    None
    """
    al_obj = aligner.results_map[gene]

    # calculate the appropriate extension of lower and upper limits of Y-axis
    max_val = np.max([np.max(np.asarray(aligner.ref_mat[al_obj.gene])), np.max(np.asarray(aligner.query_mat[al_obj.gene]))])
    min_val = np.min([np.min(np.asarray(aligner.ref_mat[al_obj.gene])), np.min(np.asarray(aligner.query_mat[al_obj.gene]))])
    locator = ticker.AutoLocator()
    breaks = locator.tick_values(min_val, max_val)
    ext = (breaks[1] - breaks[0])/2 # half of the ticker interval

    if(data is "query"):
        ax = sb.scatterplot(x=aligner.query_time, y=np.asarray(aligner.query_mat[al_obj.gene]),
                            color = 'midnightblue', alpha=alpha, legend=False, linewidth=0.3, s=size)
        plt.title('Query')
    else:
        ax = sb.scatterplot(x=aligner.ref_time, y=np.asarray(aligner.ref_mat[al_obj.gene]),
                            color = 'forestgreen', alpha=alpha, legend=False, linewidth=0.3, s=size)
        plt.title('Reference')
    plt.ylim([min_val-ext, max_val+ext])
    plt.xlabel('Pseudotime')
    plt.ylabel('Gene expression')


def plotTimeSeriesAlignment(
        gene: str,
        aligner,
        show_xticks: bool = False,
        xticks_rot: float = 0,
        linewidth: float = 4
    ) -> None:
    """
    Plot mean trends and interpolated distributions of gene expression along pseudotime

    Parameters
    ----------
    gene : str
        A gene symbol.
    aligner
        A G2G RefQueryAligner object.
    show_xticks ; bool, default=False
        Whether to show xtick marking pseudotime points (bins).
    xticks_rot : float, default=0
       Set the rotation of the xtick labels if `show_xticks=True`.
    linewidth : float, default=4
       Set the line width of the expression mean trends.

    Returns
    ----------
    None
    """
    al_obj = aligner.results_map[gene]
    ax = sb.scatterplot(x=al_obj.S.X, y=al_obj.S.Y, color = 'forestgreen', alpha=0.05, legend=False) # Ref
    ax = sb.scatterplot(x=al_obj.T.X, y=al_obj.T.Y, color = 'midnightblue', alpha=0.05, legend=False) #'Query
    al_obj.S.plot_mean_trend(color='forestgreen', linewidth=linewidth)
    al_obj.T.plot_mean_trend(color='midnightblue', linewidth=linewidth)
    plt.title(al_obj.gene)

    # remove frame
    for spine in plt.gca().spines.values():
        spine.set_visible(False)

    # remove y axes
    ax.set(yticks=[], yticklabels=[], ylabel=None)

    if(show_xticks is False):
        ax.set(xticks=[], xticklabels=[], xlabel=None)
    else:
        position = list(np.unique(al_obj.S.X))
        xvals = np.arange(1, len(position)+1).tolist()
        plt.xticks(position, xvals)
        plt.xticks(rotation=xticks_rot)
        plt.xlabel('Bins')

    for i in range(al_obj.matched_region_DE_info.shape[0]):
        S_timebin = int(al_obj.matched_region_DE_info.iloc[i]['ref_bin'])
        T_timebin = int(al_obj.matched_region_DE_info.iloc[i]['query_bin'])
        x_vals = [al_obj.matched_region_DE_info.iloc[i]['ref_pseudotime'],al_obj.matched_region_DE_info.iloc[i]['query_pseudotime']]
        y_vals = [al_obj.S.mean_trend[S_timebin ], al_obj.T.mean_trend[T_timebin]]
        plt.plot(x_vals, y_vals, color='black', linestyle='dashed', linewidth=1.5)


def plot_alignmentSim_vs_l2fc(
        x,
        dot_size: float = 100,
        dot_alpha: float = 0.6,
    ) -> None:
    """
    Visualise alignment similarity versus log2FC of mean expression

    Parameters
    ----------
    x
        The DataFrame output from `get_stat_df()`.
    dot_size : float, default=100
        Set the marker size.
    dot_alpha : float, default=0.6
        Set the marker alpha blending value, between 0 (transparent) and 1 (opaque).

    Returns
    ----------
    None
    """
    ax=sb.scatterplot(x=x['l2fc'], y=x['alignment_similarity_percentage']*100, s=dot_size, alpha=dot_alpha,
                      legend=False, hue =x['alignment_similarity_percentage'],
                      palette=sb.diverging_palette(0, 255, s=150, as_cmap=True), edgecolor='k', linewidth=0.3)
    plt.ylabel('Alignment Similarity %')
    plt.xlabel('Log2 fold change of mean expression')
    plt.grid(False)
    plt.axhline(50, color='black')
    plt.axvline(0, color='black', linestyle='dashed')


def plot_alignmentSim_vs_optCost(
        x,
        opt_cost_cut: float = 0,
        dot_size: float = 100,
        dot_alpha: float = 0.6,
    ) -> None:
    """
    Visualise alignment similarity versus optimal alignment cost

    Parameters
    ----------
    x
        The DataFrame output from `get_stat_df()`.
    opt_cost_cut : float, default=0
        Position to draw a verticle line marking the cost cutoff.
    dot_size : float, default=100
        Set the marker size.
    dot_alpha : float, default=0.6
        Set the marker alpha blending value, between 0 (transparent) and 1 (opaque).

    Returns
    ----------
    None
    """
    sb.scatterplot(x=x['opt_alignment_cost'], y=x['alignment_similarity_percentage']*100, s=dot_size, alpha=dot_alpha,
                   legend=False, hue =x['alignment_similarity_percentage'],
                   palette=sb.diverging_palette(0, 255, s=150, as_cmap=True), edgecolor='k', linewidth=0.3)
    plt.ylabel('Alignment Similarity %')
    plt.xlabel('Optimal alignment cost (nits)')
    plt.grid(False)
    plt.axhline(50, color='black')
    plt.axvline(opt_cost_cut, color='black', linestyle='dashed')
    plt.tight_layout()


def plot_alignment_path_on_given_matrix(
        mat,
        paths: list,
        cmap: Union[list, str] = 'viridis',
        title: Union[str, None] = None,
        FIGSIZE: tuple = (7,7),
    ) -> None:
    """
    Plot an alignment path and heatmap given a matrix

    Parameters
    ----------
    mat
        A 2D dataset that can be coerced into an ndarray to create a heatmap.
    path : list
        A list of X and Y coordinates to plot alignment path.
    cmap : Union[list, str], default='viridis'
        Matplotlib colormap name or list of colors.
    title : Union[str, None], default=None
       The heatmap title.
    FIGSIZE : tuple, default=(7,7)
        Set figure dimensions.

    Returns
    ----------
    None
    """
    fig, ax = plt.subplots(1,1, figsize=(FIGSIZE[0], FIGSIZE[1]))
    ax = sb.heatmap(mat, square=True, cmap='viridis', cbar=False)
    plt.xlabel("Reference", fontweight='bold')
    plt.ylabel("Query", fontweight='bold')
    ax.yaxis.set_label_position("left")
    for tick in ax.get_yticklabels():
        tick.set_rotation(360)

    if(title is None):
        ax.xaxis.tick_top() # x axis on top
        ax.xaxis.set_label_position('top')
    else:
        plt.title(title)

    for path in paths:
        path_x = [p[0]+0.5 for p in path]
        path_y = [p[1]+0.5 for p in path]
        ax.plot(path_y, path_x, color='white', linewidth=6)

    ax_divider = make_axes_locatable(ax)
    cax = ax_divider.append_axes("right", size=0.15, pad=0.1)
    cb = fig.colorbar(ax.get_children()[0], cax=cax)


def plot_distmap_with_clusters(
        aligner,
        cmap: Union[str, None] = None,
        vmin: float = 0.0,
        vmax: float = 1.0,
        genes2highlight: Union[list, None] = None,
        cbar_pad: Union[float, str] = "20%",
        FIGSIZE: tuple = (9,6),
    ) -> None:
    """
    Visualise distance matrix as heatmap with genes used in the clustering

    Parameters
    ----------
    aligner
        A G2G RefQueryAligner object.
    cmap : Union[str, None], default=None
        Matplotlib colormap name used to colour the clusters.
        The default, None, means to use G2G's `godsnot_64` colours.
    vmin : float, default=0.0
    vmax : float, default=1.0
    genes2highlight : Union[list, None], default=None
        A list of genes to show on the heatmap.
        The default, None, means to show all the genes (adjusted to show non-overlapping labels).
    cbar_pad : Union[float, str], default="20%"
        Add padding between heatmap and colourbar.
    FIGSIZE : tuple, default=(9,6)
        Set figure dimensions.

    Returns
    ----------
    None
    """
    godsnot_64 = [
    # "#000000",  # remove the black, as often, we have black colored annotation, 
    '#0173b2', '#de8f05', '#029e73', '#d55e00', '#cc78bc', '#ca9161',
    '#fbafe4', '#949494', '#ece133', '#56b4e9', # <--added colorblind palette to this
    "#FFFF00", "#1CE6FF", "#FF34FF", "#FF4A46", "#008941", "#006FA6", "#A30059",
    "#FFDBE5", "#7A4900", "#0000A6", "#63FFAC", "#B79762", "#004D43", "#8FB0FF", "#997D87",
    "#5A0007", "#809693", "#FEFFE6", "#1B4400", "#4FC601", "#3B5DFF", "#4A3B53", "#FF2F80",
    "#61615A", "#BA0900", "#6B7900", "#00C2A0", "#FFAA92", "#FF90C9", "#B903AA", "#D16100",
    "#DDEFFF", "#000035", "#7B4F4B", "#A1C299", "#300018", "#0AA6D8", "#013349", "#00846F",
    "#372101", "#FFB500", "#C2FFED", "#A079BF", "#CC0744", "#C0B9B2", "#C2FF99", "#001E09",
    "#00489C", "#6F0062", "#0CBD66", "#EEC3FF", "#456D75", "#B77B68", "#7A87A1", "#788D66",
    "#885578", "#FAD09F", "#FF8A9A", "#D157A0", "#BEC459", "#456648", "#0086ED", "#886F4C",
    "#34362D", "#B4A8BD", "#00A6AA", "#452C2C", "#636375", "#A3C8C9", "#FF913F", "#938A81",
    "#575329", "#00FECF", "#B05B6F", "#8CD0FF", "#3B9700", "#04F757", "#C8A1A1", "#1E6E00",
    "#7900D7", "#A77500", "#6367A9", "#A05837", "#6B002C", "#772600", "#D790FF", "#9B9700",
    "#549E79", "#FFF69F", "#201625", "#72418F", "#BC23FF", "#99ADC0", "#3A2465", "#922329",
    "#5B4534", "#FDE8DC", "#404E55", "#0089A3", "#CB7E98", "#A4E804", "#324E72", "#6A3A4C"]
    
    # ordering genes by packing them into their clusters
    cluster_ordered_genes = []
    cluster_ids = []
    
    cluster_lens = []
    for i in aligner.gene_clusters.keys():
        cluster_lens.append(len(aligner.gene_clusters[i]))
    c_keys = np.asarray(list(aligner.gene_clusters.keys()) ) [np.argsort(cluster_lens)[::-1]] # ordered according to cluster size
    for i in c_keys:
        cluster_ordered_genes  += aligner.gene_clusters[i]
        cluster_ids += list(np.repeat(i,len(aligner.gene_clusters[i]))) 
    temp = pd.DataFrame([cluster_ordered_genes, cluster_ids]).transpose() 
    temp.columns = ['Gene','cluster_id']

    n_clusters = len(aligner.gene_clusters.keys())
    if(n_clusters<=20):
        color_list = list(sb.color_palette('colorblind'))[0:n_clusters] 
    else:
        if(cmap is not None):
            orig_cmap = plt.cm.get_cmap(cmap)
            custom_cmap = orig_cmap(np.linspace(vmin, vmax, n_clusters))
            color_list = [mcolors.rgb2hex(custom_cmap[i]) for i in range(n_clusters)]
        else:
            color_list = godsnot_64[0:n_clusters]
        #np.random.seed(3); np.random.shuffle(color_list)

    x = dict(zip(temp['cluster_id'].unique(), color_list )) 
    rcolors = pd.Series(temp['cluster_id']).map(x)
    rcolors.name = ''
    x = aligner.DistMat[cluster_ordered_genes].loc[cluster_ordered_genes]   
    p = sb.clustermap(x.reset_index(drop=True), cmap='viridis', cbar_pos=None,
                      square=True, row_cluster=False, col_cluster=False, row_colors=rcolors,
                      dendrogram_ratio=(0.20, 0.01), figsize=(FIGSIZE[0], FIGSIZE[1]), xticklabels=False)
    if(genes2highlight is None):
        gene_labels = []
        for tick_label in p.ax_heatmap.axes.get_yticklabels():
            tick_text = tick_label.get_text()
            gene = temp.Gene.loc[int(tick_text)]
            tick_label.set_color(rcolors[int(tick_text)])
            gene_labels.append(gene)
        p.ax_heatmap.axes.set_yticklabels(gene_labels, rotation = 0) 
    else:
        tick_indices = []
        for g in genes2highlight:
            tick_indices.append(temp.index[temp['Gene']==g][0]) 
        p.ax_heatmap.axes.set_yticks(tick_indices) 
        p.ax_heatmap.axes.set_yticklabels(genes2highlight, rotation = 0) 
        
        k=0
        for tick_label in p.ax_heatmap.axes.get_yticklabels():
            tick_label.set_color(rcolors[tick_indices[k]])
            k+=1

    ax_divider = make_axes_locatable(p.ax_heatmap)
    cax = ax_divider.append_axes("right", size=0.15, pad=cbar_pad)
    cb = plt.colorbar(p.ax_heatmap.collections[0], cax=cax)

    # plotting the legend of clusters
    legend_labels = ['Cluster-'+str(k) for k in c_keys] 
    legend_patches = [mpatches.Patch(color=color_list[i], label=legend_labels[i]) for i in range(len(color_list))]
    ax = p.ax_row_dendrogram
    ax.legend(handles=legend_patches, loc='center left', bbox_to_anchor=(0, 0.5))
    ax.axis('off'); ax.set_xticks([]); ax.set_yticks([]); 

    
def resolve(regions):
    for i in range(len(regions)):
        x = list(regions[i]); x[1] = x[1]-1; regions[i] = x
    return regions

def color_al_str(
        alignment_str: str,
        cbs: bool = False,
    ) -> str:
    """
    Print ANSI coloured alignment string

    Parameters
    ----------
    alignment_str : str
        A G2G alignment string.
    cbs : bool, default=False
        Whether to use colorblind safe colours.
        If True, and matched states are coloured in blue (instead of green) and mismatches in red.

    Returns
    ----------
    str
        ANSI coloured string
    """
    D_regions = [(m.start(0), m.end(0)) for m in regex.finditer("D+", alignment_str)]
    I_regions = [(m.start(0), m.end(0)) for m in regex.finditer("I+", alignment_str)]
    M_regions = [(m.start(0), m.end(0)) for m in regex.finditer("M+", alignment_str)]
    W_regions = [(m.start(0), m.end(0)) for m in regex.finditer("W+", alignment_str)]
    V_regions = [(m.start(0), m.end(0)) for m in regex.finditer("V+", alignment_str)]
    M_regions = resolve(M_regions); D_regions = resolve(D_regions);
    I_regions = resolve(I_regions)
    W_regions = resolve(W_regions); V_regions = resolve(V_regions)
    i = 0; j = 0; m_id = 0; i_id = 0; d_id = 0; v_id = 0; w_id = 0; c = 0
    colored_string=''
            
    while(c<len(alignment_str)):
        if(alignment_str[c]=='M'):
            step = (M_regions[m_id][1] - M_regions[m_id][0] + 1)
            i = i + step; j = j + step; m_id = m_id + 1
            if(cbs is True):
                colored_string += (Main.hcolors.MBLUE + "M"*(step) + Main.hcolors.STOP)
            else:
                colored_string += (Main.hcolors.MATCH + "M"*(step) + Main.hcolors.STOP)
            # process W,V separately
        if(alignment_str[c]=='V'):
            step = (V_regions[v_id][1] - V_regions[v_id][0] + 1)
            i = i + step; v_id = v_id + 1
            if(cbs is True):
                colored_string += (Main.hcolors.MBLUE + "V"*(step) + Main.hcolors.STOP)
            else:
                colored_string += (Main.hcolors.MATCH + "V"*(step) + Main.hcolors.STOP)
        if(alignment_str[c]=='W'):
            step = (W_regions[w_id][1] - W_regions[w_id][0] + 1)
            j = j + step; w_id = w_id + 1
            if(cbs is True):
                colored_string += (Main.hcolors.MBLUE + "W"*(step) + Main.hcolors.STOP)
            else:
                colored_string += (Main.hcolors.MATCH + "W"*(step) + Main.hcolors.STOP)
        if(alignment_str[c]=='I'):
            step = (I_regions[i_id][1] - I_regions[i_id][0] + 1)
            i = i + step; i_id = i_id + 1
            colored_string += (Main.hcolors.INSERT + "I"*(step) + Main.hcolors.STOP)
        if(alignment_str[c]=='D'):
            step = (D_regions[d_id][1] - D_regions[d_id][0] + 1)
            j = j + step; d_id = d_id + 1
            colored_string += (Main.hcolors.DELETE + "D"*(step) + Main.hcolors.STOP)
        c = c + step
            
    return colored_string


def plot_alignment_str(
        alignment_str: str,
        cbs: bool = False,
    ) -> None:
    """
    Plot alignment string as a one-row heatmap

    Parameters
    ----------
    alignment_str : str
        A G2G alignment string.
    cbs : bool, default=False
        Whether to use colorblind safe colours.
        If True, and matched states are coloured in blue (instead of green) and mismatches in red.

    Returns
    ----------
    None
    """
    data = []
    for i in list(alignment_str):
        if i in ['M','W','V']:
            data.append(1)
        else:
            data.append(-1)
    data = np.array(data)

    if(cbs is True):
        # rdbu
        cmap = sb.diverging_palette(10, 240, as_cmap=True)
    else:
        # rdgn
        cmap = sb.diverging_palette(10, 133, as_cmap=True)

    sb.heatmap(data=data.reshape(1, -1), cmap=cmap, vmin=-1, vmax=1, center=0,
               annot=np.array(list(alignment_str)).reshape(1, -1),
               fmt='', cbar=False, square=True, xticklabels=[], yticklabels=[])


def plot_any_legend(text2color_map):
    legend_labels= list(text2color_map.keys())
    color_list = list(text2color_map.values())
    legend_patches = [mpatches.Patch(color=color_list[i], label=legend_labels[i]) for i in range(len(color_list))]
    fig, ax = plt.subplots()
    ax.legend(handles=legend_patches, loc='center')
    ax.axis('off'); ax.set_xticks([]); ax.set_yticks([]); 

def show_gene_alignment(
        gene: str,
        aligner,
        adata_ref,
        adata_query,
        annotation_colname: str,
        cmap: Union[list, np.ndarray, None] = None,
        cbs: bool = False,
        annotation_title: str = 'cell type compositions',
    ) -> None:
    """
    Visualise alignment in terms of both the chosen annotation compositions,
    as well as actual and interpolated gene expression.

    Parameters
    ----------
    gene : str
        A gene symbol.
    aligner
        A G2G RefQueryAligner object.
    adata_ref : AnnData
        An AnnData object containing the reference data.
    adata_query : AnnData
        An AnnData object containing the query data.
    annotation_colname : str
        The column name corresponding to annotation in the adata obs.
    cmap : Union[list, np.ndarray, None], default=None
        The mapping from data values to colour space, can be a list or np.ndarray of colours.
        This is used to colour the chosen annotation compositions.
        The default, None, means to use G2G's `vega_20` colours.
    cbs : bool, default=False
        Whether to use colorblind safe colours.
        If True, and matched states are coloured in blue (instead of green) and mismatches in red.
    annotation_title : str, default="cell type compositions"
        A string to customise annotation title (that matches the selected `annotation_colname` information).

    Returns
    ----------
    None
    """
    visualize_gene_alignment(aligner.results_map[gene].alignment_str, adata_ref, adata_query, annotation_colname, cmap=cmap,
                             annotation_title=annotation_title)
    plotTimeSeries(gene, aligner)
    aligner.results_map[gene].alignment_str
    print(color_al_str(aligner.results_map[gene].alignment_str, cbs=cbs))
    print('Optimal alignment cost:', round(aligner.results_map[gene].fwd_DP.opt_cost,3),'nits')
    print('Alignment similarity percentage:', aligner.results_map[gene].match_percentage,'%' )

    
# smoothened/interpolated mean trends + Z normalisation 
def plot_mean_trend_heatmaps(
        aligner,
        GENE_LIST: np.ndarray,
        pathway_name: str,
        cluster: Union[str, bool] = False,
        centering: bool = False,
        FIGSIZE: tuple = (7,7),
        write_file: bool = False,
    ) -> None:
    """
    Visualise standardised reference and query gene expression as heatmap

    Parameters
    ----------
    aligner
        A G2G RefQueryAligner object.
    GENE_LIST : np.ndarray
        A list of genes for exploring expression trends.
    pathway_name : str
        A name to describe the gene list. It is used as output PNG file prefix if `write_file=True`.
    cluster : Union[str, bool], default=False
        Whether to cluster the genes in the mean trends heatmaps.
        If set to `'both'` or `'Both'`, the reference and query matrices are column-wise concatenated before clustering.
    centering : bool, default=False
        Whether to show symmetric zscore colour range around zero.
        If True, `coolwarm` palette is used to show diverging colours.
    FIGSIZE : tuple, default=(7,7)
        Set figure dimensions.
    write_file : bool, default=False
        Whether to save the heatmap as a PNG file.

    Returns
    ----------
    None
    """
    S_mat = []
    T_mat = []
    S_zmat = []
    T_zmat = []

    for gene in GENE_LIST:

        fS = pd.DataFrame([aligner.results_map[gene].S.mean_trend, np.repeat('R', len(aligner.results_map[gene].S.mean_trend))]).transpose()
        fT = pd.DataFrame([aligner.results_map[gene].T.mean_trend, np.repeat('Q', len(aligner.results_map[gene].T.mean_trend))]).transpose()
        f = pd.concat([fS,fT])
        f[0] = np.asarray(f[0], dtype=np.float64)
        f['z_normalised'] = zscore(f[0])
        S_mat.append(np.asarray(f[f[1]=='R'][0]))
        T_mat.append(np.asarray(f[f[1]=='Q'][0]))
        S_zmat.append(np.asarray(f[f[1]=='R']['z_normalised']))
        T_zmat.append(np.asarray(f[f[1]=='Q']['z_normalised']))
    S_mat = pd.DataFrame(S_mat)
    T_mat = pd.DataFrame(T_mat)
    S_zmat = pd.DataFrame(S_zmat)
    T_zmat = pd.DataFrame(T_zmat)
    
    S_mat.index = GENE_LIST
    T_mat.index = GENE_LIST
    S_zmat.index = GENE_LIST
    T_zmat.index = GENE_LIST

    print('- Plotting z-normalised interpolated mean trends')
    plot_heatmaps(S_zmat, T_zmat, GENE_LIST, pathway_name, cluster=cluster, centering=centering, FIGSIZE=FIGSIZE, write_file=write_file)

def plot_heatmaps(
        mat_ref,
        mat_query,
        GENE_LIST: np.ndarray,
        pathway_name: str,
        cluster: Union[str, bool] = False,
        centering: bool = False,
        FIGSIZE: tuple = (7,7),
        write_file: bool = False,
    ) -> None:
    """
    Visualise reference and query matrices as heatmap

    Parameters
    ----------
    mat_ref
        A 2D matrix representing reference dataset.
    mat_query
        A 2D matrix representing query dataset.
    GENE_LIST : np.ndarray
        A list of genes for exploring expression trends.
    pathway_name : str
        A name to describe the gene list. It is used as output PNG file prefix if `write_file=True`.
    cluster : Union[str, bool], default=False
        Whether to cluster the genes in the mean trends heatmaps.
        If set to `'both'` or `'Both'`, the reference and query matrices are column-wise concatenated before clustering.
    centering : bool, default=False
        Whether to show symmetric zscore colour range around zero.
        If True, `coolwarm` palette is used to show diverging colours.
    FIGSIZE : tuple, default=(7,7)
        Set figure dimensions.
    write_file : bool, default=False
        Whether to save the heatmap as a PNG file.

    Returns
    ----------
    None
    """
    if(cluster):
        if(isinstance(cluster, str) and cluster.casefold() == "both"):
            # combine both matrices to perform row clustering-wise (of genes)
            g=sb.clustermap(pd.concat([mat_ref,mat_query], axis=1), figsize=(0.4,0.4), col_cluster=False, cbar_pos=None)
        else:
            # default to cluster on ref matrix
            g=sb.clustermap(mat_ref, figsize=(0.4,0.4), col_cluster=False, cbar_pos=None)
        gene_order = g.dendrogram_row.reordered_ind
        plt.close(g.fig)
        mat_ref = mat_ref.loc[GENE_LIST[gene_order]]
        mat_query = mat_query.loc[GENE_LIST[gene_order]]

    max_val = np.max([np.max(mat_ref),np.max(mat_query)])
    min_val = np.min([np.min(mat_ref),np.min(mat_query)])
    if(centering):
        # center the colormap at 0
        center = 0
        # use diverging colours
        cmap = sb.color_palette("coolwarm", as_cmap=True)
        # make symmetric zscore range around zero
        max_val = np.max([np.abs(min_val), np.abs(max_val)])
        min_val = -max_val
    else:
        center = None
        cmap = None

    fig, ax = plt.subplots(1, 2, figsize=(FIGSIZE[0], FIGSIZE[1]))
    fig.subplots_adjust(wspace=0.05)

    plt.subplot(1,2,1)
    # Plot heatmap without colorbar
    ax = sb.heatmap(mat_ref, vmax=max_val, vmin=min_val, xticklabels=True, yticklabels=True, cmap=cmap, center=center, cbar=False)
    ax.set_title('Reference', fontweight='bold')
    ax.yaxis.set_label_position("left")
    for tick in ax.get_yticklabels():
        tick.set_rotation(360)

    ax_divider = make_axes_locatable(ax)
    # Add an Axes above the main Axes.
    cax = ax_divider.append_axes("top", size=0.15, pad=0.4)
    # Make colorbar for heatmap
    cb = fig.colorbar(ax.get_children()[0], cax=cax, orientation="horizontal")
    # Change tick position to top
    cax.xaxis.set_ticks_position("top")

    plt.subplot(1,2,2)
    ax = sb.heatmap(mat_query, vmax=max_val, vmin=min_val, xticklabels=True, yticklabels=False, cmap=cmap, center=center, cbar=False)
    ax.set_title('Query', fontweight='bold')

    ax_divider = make_axes_locatable(ax)
    cax = ax_divider.append_axes("top", size=0.15, pad=0.4)
    cb = fig.colorbar(ax.get_children()[0], cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")

    if(write_file):
        plt.savefig(pathway_name+'_heatmap.png', bbox_inches='tight')
    plt.show()


def plot_pseudotime_dists_with_interpolation_points(
        adata_ref,
        adata_query,
        n_bins: int,
        FIGSIZE: tuple = (4,3),
    ) -> None:
    """
    Visualise the distribution of pseudotime observations

    Parameters
    ----------
    adata_ref : AnnData
        An AnnData object containing the reference data.
    adata_query : AnnData
        An AnnData object containing the query data.
    n_bins : int
        The number of discrete pseudotime points (or bins).
    FIGSIZE : tuple, default=(4,3)
        Set figure dimensions.

    Returns
    ----------
    None
    """
    plt.figure(figsize=(FIGSIZE[0], FIGSIZE[1]))
    sb.kdeplot(adata_ref.obs.time, fill=True, color='forestgreen')
    sb.kdeplot(adata_query.obs.time, fill=True, color='midnightblue')
    vlines = np.linspace(0,1,n_bins)
    for v in vlines:
        plt.axvline(x=v, color='black', linewidth=1)
    plt.xlim([0,1])
    plt.title('Interpolation points')
