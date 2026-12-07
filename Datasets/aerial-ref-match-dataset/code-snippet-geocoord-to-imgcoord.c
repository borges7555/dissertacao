typedef struct {
  /** Exterior orientation: ground to image rotation matrix (can be non-orthogonal for micmac data) */
  double R[3][3];
  /** Exterior orientation: camera position */
  double T[3];
  /** focal length in pixels */
  double focal_length;
  /** principal point x,y (image coordinates, in pixels) */
  double principal_point[2];
  /** distortion parameters */
  int nA;
  double *A;

} XDibFrameCamera;



/** input: X, Y, Z, returns col,row */
int XDibFrameCameraGeo2Img(XDibFrameCamera *cam, double X, double Y, double Z, double *col, double *row)
{
    double col_num, row_num, den, r, dr, dx, dy;

  X -= cam->T[0];
  Y -= cam->T[1];
  Z -= cam->T[2];

  col_num = cam->R[0][0]*X + cam->R[0][1]*Y + cam->R[0][2]*Z;
  row_num = cam->R[1][0]*X + cam->R[1][1]*Y + cam->R[1][2]*Z;
  den = cam->R[2][0]*X + cam->R[2][1]*Y + cam->R[2][2]*Z;

  *col = cam->focal_length * col_num / den;
  *row = -cam->focal_length * row_num / den;

  r = sqrt(*col* *col + *row * *row);
  dr  = cam->A[0]*(r*r*r - r*cam->A[2]*cam->A[2]) + cam->A[1]*(r*r*r*r*r-r*cam->A[2]*cam->A[2]*cam->A[2]*cam->A[2]);
  dx = dr/r**col;
  dy = dr/r**row;
  *col += dx ;
  *row += dy ;
  *col += cam->principal_point[0];
  *row += cam->principal_point[1];
 
  return 1;
}
