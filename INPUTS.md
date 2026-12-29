# Input tables

Column names are case-sensitive. Only the headers are provided here. To preserve grouping and privacy, obtain the source records under the applicable data terms and build all prediction tables locally.

## tcga_linked.csv

One record per TCGA patient. Use pseudonymous TCGA case codes with the two-character tissue source in the second field. Survival time is in days. Unknown event status and nonpositive follow-up are excluded.

~~~text
cohort,case,model,q,width,IEI,sharpness,barrier,dimension,perimeter_area,mean_cd8,mean_CAF,epithelial_mean,sites,mpp,age,male,smoking,stage,hpv,radiation,site,raw_site,OS,OS_days,PFI,PFI_days,bulk_cd8,bulk_t,CD8A,CD8B,markers,residual,Malignant,T_cell,B_cell,Fibroblast,Macrophage,Endothelial,Mast,Dendritic,tertile
~~~

## slide_geometry.csv.gz

One row per slide and geometry setting. The analysis uses the TCGA context model, 100 µm band and median threshold. It drops each tissue source and refits an adjusted Cox model on a fixed scale.

~~~text
case,slide,cohort,model,mpp,q,width,IEI,sharpness,barrier,dimension,perimeter_area,mean_cd8,edge_cd8,core_cd8,mean_CAF,epithelial_mean,sites,interface_sites,inside_sites,boundary_mm,spacing_um,grid,tissue,ink,flat,kept,macenko
~~~

## Expected reference run

The all-source overall survival estimate is 0.849706. The analysis omitting the largest source has 306 patients, 107 deaths and a hazard ratio of 0.970952.
