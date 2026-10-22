import os 
import numpy as np 
import networkx as nx 

# OpenCASCADE core modules 
from OCP.TDocStd import TDocStd_Document 
from OCP.XCAFApp import XCAFApp_Application 
from OCP.STEPCAFControl import STEPCAFControl_Reader 
from OCP.XCAFDoc import XCAFDoc_DocumentTool 
from OCP.TCollection import TCollection_ExtendedString 
from OCP.TDataStd import TDataStd_Name 
from OCP.TDF import TDF_Label, TDF_LabelSequence 
from OCP.TopExp import TopExp_Explorer, TopExp 
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE 
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape 
from OCP.TopoDS import TopoDS 

# OpenCASCADE geometric property and calculation modules 
from OCP.BRepGProp import BRepGProp 
from OCP.GProp import GProp_GProps 
from OCP.BRepAdaptor import BRepAdaptor_Surface 
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt, gp_Vec

def build_face_adjacency_graph(step_file_path): 
    """ 
    Reads a STEP file, extracts custom face names, calculates  
    14 geometric properties per face (including global centroid distance and normal vectors), 
    and outputs a NetworkX graph. 
    """ 
    FAG = nx.Graph() 
     
    # 1. Initialize the OpenCASCADE XDE metadata document 
    app = XCAFApp_Application.GetApplication_s() 
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF")) 
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc) 
     
    # 2. Configure and read the STEP file 
    caf_reader = STEPCAFControl_Reader() 
    caf_reader.SetNameMode(True)  # Forces reader to find your custom SOLIDWORKS names 
     
    status = caf_reader.ReadFile(step_file_path) 
    if not caf_reader.Transfer(doc): 
        raise RuntimeError(f"Failed to parse STEP file: {step_file_path}") 
         
    # 3. Retrieve the main 3D solid body geometry 
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()) 
    free_shapes = TDF_LabelSequence() 
    shape_tool.GetFreeShapes(free_shapes) 
    if free_shapes.IsEmpty(): 
        raise ValueError("The STEP file contains no valid solid bodies.") 
    main_label = free_shapes.Value(1) 
    main_shape = shape_tool.GetShape_s(main_label) 
     
    # Helper to look up embedded face name strings 
    def get_face_label(f_shape): 
        label = TDF_Label() 
        if shape_tool.FindSubShape(main_label, f_shape, label) and not label.IsNull(): 
            name_attr = TDataStd_Name() 
            if label.FindAttribute(TDataStd_Name.GetID(), name_attr): 
                return str(name_attr.Get().ToCString()) 
        return "" 

    # ---- STEP 4: CALCULATE GLOBAL PART CENTROID ---- 
    global_props = GProp_GProps() 
    BRepGProp.VolumeProperties_s(main_shape, global_props)  
    global_centroid = global_props.CentreOfMass() 
    global_center_coords = np.array([global_centroid.X(), global_centroid.Y(), global_centroid.Z()], dtype=np.float32) 

    # ---- STEP 5: GENERATE NODES & CALCULATE GEOMETRIC FEATURES ---- 
    face_explorer = TopExp_Explorer(main_shape, TopAbs_FACE) 
    face_records = []

    def get_face_id(face):
        for known_face, face_id in face_records:
            if face.IsSame(known_face):
                return face_id
        return None

    unlabeled_counter = 0 
     
    while face_explorer.More(): 
        current_face = TopoDS.Face_s(face_explorer.Current()) 
        face_name = get_face_label(current_face) 
         
        if face_name and face_name.strip() != "": 
            final_id = face_name 
            y_label = 1  
        else: 
            final_id = f"unlabeled_{unlabeled_counter}" 
            unlabeled_counter += 1 
            y_label = 0  
             
        face_records.append((current_face, final_id))
         
        # A. Calculate Area and Center of Mass (Centroid) 
        props = GProp_GProps() 
        BRepGProp.SurfaceProperties_s(current_face, props) 
        surface_area = props.Mass()  
        centroid = props.CentreOfMass() 
        centroid_coords = [centroid.X(), centroid.Y(), centroid.Z()] 
         
        # B. Distance from Global Centroid 
        face_center_coords = np.array(centroid_coords, dtype=np.float32) 
        distance_from_centroid = float(np.linalg.norm(face_center_coords - global_center_coords)) 
         
        # C. NEW FEATURE EXTRACTION: Face Normal Vector at Midpoint
        surface_adaptor = BRepAdaptor_Surface(current_face)
        
        # Get parametric bounds (U min/max, V min/max)
        u_min = surface_adaptor.FirstUParameter()
        u_max = surface_adaptor.LastUParameter()
        v_min = surface_adaptor.FirstVParameter()
        v_max = surface_adaptor.LastVParameter()
        
        # Calculate midpoints of U and V parameters
        u_mid = (u_min + u_max) / 2.0
        v_mid = (v_min + v_max) / 2.0
        
        # Evaluate first derivatives to find the normal vector
        p_pt = gp_Pnt()
        d1_u = gp_Vec()
        d1_v = gp_Vec()
        surface_adaptor.D1(u_mid, v_mid, p_pt, d1_u, d1_v)
        
        # Cross product of partial derivatives gives the raw normal vector
        normal_raw = d1_u.Crossed(d1_v)
        
        # Normalize to a unit vector and handle edge-case flat surfaces
        if normal_raw.SquareMagnitude() > 1e-9:
            normal_raw.Normalize()
            # Invert normal if the face topology is reversed relative to surface orientation
            if current_face.Orientation() == 1: # 1 corresponds to TopAbs_REVERSED
                normal_raw.Reverse()
            normal_vector = [normal_raw.X(), normal_raw.Y(), normal_raw.Z()]
        else:
            normal_vector = [0.0, 0.0, 1.0] # Fallback standard plane normal vector
            
        # D. Count bounding edges 
        edge_count = 0 
        edge_explorer = TopExp_Explorer(current_face, TopAbs_EDGE) 
        while edge_explorer.More(): 
            edge_count += 1 
            edge_explorer.Next() 
             
        # E. Find Geometric Surface Type 
        surface_type_enum = int(surface_adaptor.GetType()) 
         
        # F. Convert surface type into a clean 5-dimensional One-Hot Vector 
        one_hot_type = [0, 0, 0, 0, 0] 
        if surface_type_enum == 0:    one_hot_type[0] = 1  # Plane 
        elif surface_type_enum == 1:  one_hot_type[1] = 1  # Cylinder 
        elif surface_type_enum == 2:  one_hot_type[2] = 1  # Cone 
        elif surface_type_enum == 3:  one_hot_type[3] = 1  # Sphere 
        else:                         one_hot_type[4] = 1  # Torus / B-Spline / Other 
         
        # G. Combine features into a single 14-Dimensional Vector 
        # 5 (one-hot) + 1 (area) + 1 (edge count) + 3 (centroid) + 1 (distance) + 3 (normal) = 14 attributes 
        feature_vector = (
            one_hot_type + 
            [surface_area, edge_count] + 
            centroid_coords + 
            [distance_from_centroid] + 
            normal_vector
        ) 
         
        FAG.add_node( 
            final_id,  
            x=np.array(feature_vector, dtype=np.float32), 
            y=y_label 
        ) 
        face_explorer.Next() 
  
    # ---- STEP 6: GENERATE EDGES (FIND ADJACENT FACES VIA SHARED EDGES) ---- 
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape() 
    TopExp.MapShapesAndAncestors_s(main_shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map) 
     
    for i in range(1, edge_face_map.Extent() + 1): 
        face_list = edge_face_map.FindFromIndex(i) 
         
        if face_list.Extent() == 2:
            face_a = TopoDS.Face_s(face_list.First())
            face_b = TopoDS.Face_s(face_list.Last())
            id_A = get_face_id(face_a)
            id_B = get_face_id(face_b)
             
            if id_A and id_B: 
                FAG.add_edge(id_A, id_B) 
                 
    return FAG 

# --- Execution Test --- 
if __name__ == "__main__": 
    step_file = "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/STEP_Files/Part1_0.step"  
     
    if os.path.exists(step_file): 
        graph = build_face_adjacency_graph(step_file) 
        print("Success! Graph created.") 
        print(f"Total Nodes: {graph.number_of_nodes()}") 
        print(f"Total Edges: {graph.number_of_edges()}")
       
        sample_node = list(graph.nodes())[0] 
        node_data = graph.nodes[sample_node]
        x_vec = node_data["x"]

        feature_names = [
            "surface_is_plane",
            "surface_is_cylinder",
            "surface_is_cone",
            "surface_is_sphere",
            "surface_is_other",
            "surface_area",
            "edge_count",
            "centroid_x",
            "centroid_y",
            "centroid_z",
            "distance_from_global_centroid",
            "normal_x",
            "normal_y",
            "normal_z",
        ]

        print(f"\nSample Node ID: {sample_node}")
        print(f" -> Label (y): {node_data['y']}")
        print(" -> Features:")
        for name, value in zip(feature_names, x_vec):
            print(f"    {name}: {value}")

    else: 
        print(f"File not found: {step_file}") 
