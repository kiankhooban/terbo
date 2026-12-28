import java.io.*; import java.util.*; import java.nio.charset.StandardCharsets;
public class TercomTokens { public static void main(String[] a) throws Exception {
 BufferedReader r=new BufferedReader(new InputStreamReader(System.in)); PrintStream o=new PrintStream(System.out,false,"UTF-8"); String l;
 while((l=r.readLine())!=null){ String[] p=l.split(" ",-1); String s=new String(Base64.getDecoder().decode(p[2]),StandardCharsets.UTF_8);
  String[] t=ter.core.Normalizer.tokenize(s,true,p[0].equals("1"),p[1].equals("1"),false);
  StringBuilder b=new StringBuilder(); for(String x:t) if(!x.isEmpty()) b.append(b.length()>0?" ":"").append(x);
  o.println(p[0]+" "+p[1]+" "+p[2]+" "+Base64.getEncoder().encodeToString(b.toString().getBytes(StandardCharsets.UTF_8))); } o.flush(); } }
