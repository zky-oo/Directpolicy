"""Run from r6_allterrain_20261219 via ssh on CPU. Provide the path to the R1 sampler replay in stdin before this block."""
for skill in sorted(set(ds.skills)):
    i=ids[np.array([s==skill for s in ds.skills])[ix]]
    f=i[arr[i,3]]
    print(skill,len(i),len(f),round(len(f)*100/len(i),3),len(np.unique(f)),len(np.unique(i)),int(arr[i,4].sum()))
